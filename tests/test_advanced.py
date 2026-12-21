import asyncio
import json

import numpy as np
import pytest

from citewise.feedback.contextual import FEATURES, LinUCB, question_features
from citewise.feedback.cost import estimate_cost
from citewise.main import simulate_contextual


def test_question_features():
    x = question_features("Compare RAG and fine-tuning trade-offs over the next 5 years")
    f = dict(zip(FEATURES, x))
    assert f["bias"] == 1 and f["comparison"] == 1 and f["future_or_trend"] == 1 and f["has_number"] == 1
    assert dict(zip(FEATURES, question_features("What is LoRA?")))["definition"] == 1


def test_linucb_learns_context_dependent_choice(tmp_path):
    rng = np.random.default_rng(0)
    q_def, q_cmp = "What is RAG?", "Compare RAG versus fine-tuning"
    best = {q_def: "focused", q_cmp: "thorough"}
    lin = LinUCB(["focused", "balanced", "thorough"], path=tmp_path / "l.json")
    for _ in range(300):
        q = q_def if rng.random() < 0.5 else q_cmp
        a = lin.select(q)
        lin.update(q, a, float(a == best[q]) + rng.normal(0, 0.05))
    assert lin.select(q_def) == "focused" and lin.select(q_cmp) == "thorough"
    reloaded = LinUCB(["focused", "balanced", "thorough"], path=tmp_path / "l.json")
    assert reloaded.select(q_cmp) == "thorough" and sum(reloaded.n.values()) == 300


def test_contextual_beats_global_in_simulation(tmp_path):
    res = simulate_contextual(runs=600, out=str(tmp_path / "c.png"))
    assert res["final_regret"]["linucb"] < 0.5 * res["final_regret"]["ucb"]
    assert res["linucb_choice_by_question_type"] == {
        "definition": "focused",
        "comparison": "thorough",
        "forecast": "balanced",
    }


def test_cost_estimate(monkeypatch):
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}
    assert estimate_cost(usage, "openai/gpt-4o-mini") == pytest.approx(0.15 + 0.30)
    assert estimate_cost(usage, "unknown/model") is None and estimate_cost(None, "openai/gpt-4o-mini") is None
    monkeypatch.setenv("CITEWISE_PRICE_IN", "1")
    monkeypatch.setenv("CITEWISE_PRICE_OUT", "2")
    assert estimate_cost(usage, "unknown/model") == pytest.approx(2.0)


def _call(mcp, name, args):
    result = asyncio.run(mcp.call_tool(name, args))
    content = result[0] if isinstance(result, tuple) else result
    return content[0].text


def test_mcp_server_exposes_tools():
    from citewise.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"check_question", "research", "score_markdown_report", "build_references", "learning_stats"}


def test_mcp_tools_work_without_api_keys():
    from citewise.mcp_server import mcp

    assert (
        json.loads(_call(mcp, "check_question", {"question": "asdkjhaskdjh quantum potato?"}))["researchable"] is False
    )
    refs = _call(mcp, "build_references", {"sources_json": json.dumps([{"title": "A", "url": "https://a.org"}])})
    assert "1. A." in refs
    score = json.loads(_call(mcp, "score_markdown_report", {"markdown": "# T\n## Abstract\nx", "target_sources": 3}))
    assert 0 <= score["total"] <= 1
    assert "error" in json.loads(_call(mcp, "research", {"question": "What is RAG?", "strategy": "bogus"}))
