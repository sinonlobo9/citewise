"""Run the regression suite in evals/queries.yaml and report pass/fail per case.

citewise-eval            # needs OPENAI_API_KEY and SERPLY_API_KEY
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .main import run


def check(case: dict, record: dict) -> tuple[bool, str]:
    exp = case["expect"]
    researched = record.get("status") == "completed"
    if researched != exp["researchable"]:
        return False, f"expected researchable={exp['researchable']}, got status={record.get('status')}"
    if researched:
        n = record["reward"]["n_references"]
        if n < exp.get("min_references", 0):
            return False, f"only {n} references"
        if record["reward"]["dangling_citations"]:
            return False, "report cites references that do not exist"
    return True, "ok"


def main(path: str = "evals/queries.yaml") -> None:
    cases = yaml.safe_load(Path(path).read_text())
    rows = []
    for case in cases:
        rec = run(case["query"], strategy="balanced")  # fixed strategy so runs are comparable
        ok, why = check(case, rec)
        rows.append(
            {
                "id": case["id"],
                "pass": ok,
                "why": why,
                "reward": rec.get("reward", {}).get("total"),
                "seconds": rec.get("seconds"),
            }
        )
        print(f"{case['id']}: {'PASS' if ok else 'FAIL'} - {why}")
    Path("evals/last_run.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} passed")


if __name__ == "__main__":
    main()
