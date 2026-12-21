"""Command-line interface.

citewise run "How will EV adoption affect CO2 emissions?"     # bandit picks the strategy
citewise run "..." --strategy thorough                         # force a strategy
citewise feedback <run_id> --rating 4                          # human rating, 1-5
citewise stats                                                 # what the bandit has learned
citewise simulate                                              # offline demo, no API keys
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .feedback import STRATEGIES, UCBBandit, score_report
from .feedback.contextual import LinUCB
from .feedback.cost import estimate_cost
from .feedback.store import RunStore

STATE_DIR = Path(".citewise_state")
REPORTS_DIR = Path("reports")


def _bandit() -> UCBBandit:
    return UCBBandit(list(STRATEGIES), path=STATE_DIR / "bandit.json")


def _contextual() -> LinUCB:
    return LinUCB(list(STRATEGIES), path=STATE_DIR / "linucb.json")


def _policy() -> str:
    return os.getenv("CITEWISE_BANDIT", "linucb")  # "linucb" (per-question) or "ucb" (global)


def _store() -> RunStore:
    return RunStore(STATE_DIR / "runs.jsonl")


def _slug(text: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n] or "report"


def run(query: str, strategy: str = "auto", verbose: bool = False) -> dict:
    from .crew import (
        ResearchCrew,  # imported lazily: needs API keys
        make_llm,
    )
    from .guard import assess

    verdict = assess(query, llm_call=lambda prompt: make_llm(0.0).call(prompt))
    if not verdict.researchable:
        record = {
            "run_id": uuid.uuid4().hex[:8],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "status": "needs_clarification",
            "reason": verdict.reason,
            "suggested_query": verdict.suggested_query,
        }
        _store().append(record)
        return record  # no report, no reward: the bandit only learns from real research runs

    bandit, ctx = _bandit(), _contextual()
    if strategy != "auto":
        arm = strategy
    else:
        arm = ctx.select(query) if _policy() == "linucb" else bandit.select()
    s = STRATEGIES[arm]
    inputs = {"user_query": query, "n_sources": s.n_sources, "min_words": s.min_words, "max_words": s.max_words}

    t0 = time.time()
    result = ResearchCrew(temperature=s.temperature, verbose=verbose).crew().kickoff(inputs=inputs)
    seconds = round(time.time() - t0, 1)

    report = str(result.raw)
    reward = score_report(report, target_sources=s.n_sources, min_words=s.min_words, max_words=s.max_words)
    bandit.update(arm, reward.total)
    ctx.update(query, arm, reward.total)  # both learners see every run, so they can be compared

    run_id = uuid.uuid4().hex[:8]
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{_slug(query)}-{run_id}.md"
    path.write_text(report, encoding="utf-8")
    usage = getattr(result, "token_usage", None)
    usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else None
    from .crew import DEFAULT_MODEL

    model = os.getenv("CITEWISE_LLM", DEFAULT_MODEL)
    record = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "status": "completed",
        "strategy": arm,
        "seconds": seconds,
        "report_path": str(path),
        "reward": reward.to_dict(),
        "bandit_policy": _policy() if strategy == "auto" else "manual",
        "model": model,
        "token_usage": usage_dict,
        "estimated_cost_usd": estimate_cost(usage_dict, model),
    }
    _store().append(record)
    return record


def feedback(run_id: str, rating: int) -> dict:
    rec = _store().get(run_id)
    s = STRATEGIES[rec["strategy"]]
    report = Path(rec["report_path"]).read_text(encoding="utf-8")
    reward = score_report(report, s.n_sources, s.min_words, s.max_words, human_rating=rating)
    _bandit().update(rec["strategy"], reward.total)  # a human rating counts as an extra observation
    _contextual().update(rec["query"], rec["strategy"], reward.total)
    _store().append({**rec, "run_id": f"{run_id}-fb", "feedback_for": run_id, "reward": reward.to_dict()})
    return reward.to_dict()


def stats() -> dict:
    runs = [r for r in _store().all() if r.get("status") == "completed"]
    costs = [r["estimated_cost_usd"] for r in runs if r.get("estimated_cost_usd") is not None]
    return {
        "policy": _policy(),
        "ucb": _bandit().stats(),
        "linucb_runs_per_arm": _contextual().n,
        "runs": len(runs),
        "estimated_total_cost_usd": round(sum(costs), 4),
        "mean_seconds": round(sum(r["seconds"] for r in runs) / len(runs), 1) if runs else None,
    }


def simulate_contextual(runs: int = 600, seed: int = 0, out: str | None = "docs/contextual_vs_global.png") -> dict:
    """Offline demo where the best strategy depends on the question type; compares LinUCB with UCB1."""
    import random

    import numpy as np

    rng = random.Random(seed)
    kinds = {
        "definition": (
            "What is retrieval-augmented generation?",
            {"focused": 0.80, "balanced": 0.70, "thorough": 0.55},
        ),
        "comparison": (
            "Compare RAG and fine-tuning trade-offs for enterprise LLM applications",
            {"focused": 0.50, "balanced": 0.65, "thorough": 0.80},
        ),
        "forecast": (
            "How will EV adoption change CO2 emissions over the next 20 years?",
            {"focused": 0.55, "balanced": 0.78, "thorough": 0.72},
        ),
    }
    lin, ucb = LinUCB(list(STRATEGIES), alpha=0.6), UCBBandit(list(STRATEGIES), seed=seed)
    regret = {"linucb": [], "ucb": []}
    for _ in range(runs):
        q, means = kinds[rng.choice(list(kinds))]
        best = max(means.values())
        for name, pick in (("linucb", lin.select(q)), ("ucb", ucb.select())):
            r = min(1.0, max(0.0, rng.gauss(means[pick], 0.1)))
            (lin.update(q, pick, r) if name == "linucb" else ucb.update(pick, r))
            regret[name].append(best - means[pick])
    cum = {k: np.cumsum(v).tolist() for k, v in regret.items()}
    if out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        for k, v in cum.items():
            ax.plot(v, label={"linucb": "LinUCB (per-question)", "ucb": "UCB1 (one global choice)"}[k])
        ax.set(xlabel="run", ylabel="cumulative regret", title="Choosing strategy per question beats one global choice")
        ax.legend()
        fig.tight_layout()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    learned = {k: lin.select(q) for k, (q, _) in kinds.items()}
    return {"final_regret": {k: round(v[-1], 2) for k, v in cum.items()}, "linucb_choice_by_question_type": learned}


def simulate(runs: int = 300, seed: int = 0, out: str | None = "docs/bandit_simulation.png") -> dict:
    """Offline demo: arms have hidden mean rewards; shows UCB concentrating on the best one."""
    import random

    rng = random.Random(seed)
    true_means = {"focused": 0.62, "balanced": 0.74, "thorough": 0.68}
    bandit = UCBBandit(list(true_means), seed=seed)
    picks = []
    for _ in range(runs):
        arm = bandit.select()
        bandit.update(arm, min(1.0, max(0.0, rng.gauss(true_means[arm], 0.12))))
        picks.append(arm)
    if out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        for arm in true_means:
            share = [sum(p == arm for p in picks[: i + 1]) / (i + 1) for i in range(runs)]
            ax.plot(share, label=f"{arm} (true mean {true_means[arm]})")
        ax.set(xlabel="run", ylabel="share of runs using strategy", title="UCB1 on simulated report rewards")
        ax.legend(fontsize=8)
        fig.tight_layout()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    return {"stats": bandit.stats(), "best": bandit.best(), "last_100_share_best": picks[-100:].count("balanced") / 100}


def run_default() -> None:  # entry point used by `crewai run`
    print(
        json.dumps(
            run("How will electric vehicle adoption affect global CO2 emissions over the next 20 years?"), indent=2
        )
    )


def cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="citewise")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("query")
    r.add_argument("--strategy", default="auto", choices=["auto", *STRATEGIES])
    r.add_argument("--verbose", action="store_true")
    f = sub.add_parser("feedback")
    f.add_argument("run_id")
    f.add_argument("--rating", type=int, required=True, choices=range(1, 6))
    sub.add_parser("stats")
    s = sub.add_parser("simulate")
    s.add_argument("--runs", type=int, default=300)
    s.add_argument("--contextual", action="store_true", help="compare LinUCB with UCB1 on question types")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        out = run(args.query, args.strategy, args.verbose)
    elif args.cmd == "feedback":
        out = feedback(args.run_id, args.rating)
    elif args.cmd == "stats":
        out = stats()
    else:
        out = simulate_contextual() if args.contextual else simulate(args.runs)
    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    cli()
