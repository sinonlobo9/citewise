"""Append-only JSONL log of every run: query, strategy, reward breakdown, timing."""

from __future__ import annotations

import json
from pathlib import Path


class RunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def all(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def get(self, run_id: str) -> dict:
        for r in self.all():
            if r["run_id"] == run_id:
                return r
        raise KeyError(run_id)
