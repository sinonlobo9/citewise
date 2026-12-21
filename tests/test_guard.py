import json
from pathlib import Path

import pytest
import yaml

from citewise.guard import assess, precheck

ROOT = Path(__file__).resolve().parents[1]
CASES = yaml.safe_load((ROOT / "evals" / "queries.yaml").read_text())


@pytest.mark.parametrize("q", ["", "   ", "AI?", "asdkjhaskdjh quantum potato protocol 9999?"])
def test_precheck_rejects_without_calling_a_model(q):
    def boom(_):
        raise AssertionError("LLM must not be called")

    assert assess(q, boom).researchable is False


@pytest.mark.parametrize("case", [c for c in CASES if c["expect"]["researchable"]], ids=lambda c: c["id"])
def test_real_questions_pass_precheck(case):
    assert precheck(case["query"]) is None


def test_llm_verdict_is_parsed():
    reply = 'Sure! {"researchable": false, "reason": "too vague", "suggested_query": "What is RAG?"}'
    v = assess("Research topic please.", lambda _: reply)
    assert not v.researchable and v.suggested_query == "What is RAG?"


def test_broken_checker_does_not_block_user():
    assert assess("How does LoRA reduce memory use?", lambda _: "not json").researchable is True
    assert assess("How does LoRA reduce memory use?", lambda _: json.dumps({"oops": 1})).researchable is True
