"""UCB1 multi-armed bandit over research strategies.

Each run, the bandit picks a strategy (how many sources to gather, how long the report
should be, how creative the writer is). After the run the report is scored and the
reward updates that strategy's estimate. Over many runs the assistant shifts toward
the strategy that produces the best-rated reports, while UCB keeps exploring arms it
is still uncertain about. State is a small JSON file, so learning persists across runs.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Strategy:
    name: str
    n_sources: int
    max_words: int
    temperature: float

    @property
    def min_words(self) -> int:
        return self.max_words // 3


STRATEGIES: dict[str, Strategy] = {
    s.name: s
    for s in (
        Strategy("focused", n_sources=3, max_words=700, temperature=0.3),
        Strategy("balanced", n_sources=5, max_words=1100, temperature=0.5),
        Strategy("thorough", n_sources=7, max_words=1600, temperature=0.5),
    )
}


class UCBBandit:
    def __init__(self, arms: list[str], path: str | Path | None = None, c: float = 1.0, seed: int | None = None):
        self.arms = list(arms)
        self.path = Path(path) if path else None
        self.c = c
        self.rng = random.Random(seed)
        self.counts = {a: 0 for a in self.arms}
        self.means = {a: 0.0 for a in self.arms}
        if self.path and self.path.exists():
            state = json.loads(self.path.read_text())
            for a in self.arms:
                self.counts[a] = int(state.get(a, {}).get("n", 0))
                self.means[a] = float(state.get(a, {}).get("mean", 0.0))

    def select(self) -> str:
        untried = [a for a in self.arms if self.counts[a] == 0]
        if untried:
            return self.rng.choice(untried)
        total = sum(self.counts.values())
        return max(self.arms, key=lambda a: self.means[a] + self.c * math.sqrt(2 * math.log(total) / self.counts[a]))

    def update(self, arm: str, reward: float) -> None:
        if arm not in self.counts:
            raise KeyError(f"unknown arm {arm!r}")
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]
        self.save()

    def best(self) -> str:
        return max(self.arms, key=lambda a: (self.means[a], self.counts[a]))

    def stats(self) -> dict:
        return {a: {"n": self.counts[a], "mean": round(self.means[a], 4)} for a in self.arms}

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.stats(), indent=2))
