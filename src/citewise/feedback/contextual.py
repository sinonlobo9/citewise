"""LinUCB contextual bandit (Li et al., 2010): choose a research strategy *per question*.

UCB1 learns one best strategy overall. But a "compare X and Y over 20 years" question
may deserve the thorough strategy while "what is X" is best served by the focused one.
LinUCB models each strategy's reward as a linear function of question features and
adds an exploration bonus from the uncertainty of that estimate:

    a = argmax_a  theta_a . x  +  alpha * sqrt(x^T A_a^-1 x)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

FEATURES = ("bias", "long_question", "comparison", "why_how", "definition", "future_or_trend", "has_number")


def question_features(q: str) -> np.ndarray:
    t = q.lower()
    return np.array(
        [
            1.0,
            float(len(t.split()) > 12),
            float(bool(re.search(r"\b(compare|versus|vs\.?|trade-?offs?|differences?|between)\b", t))),
            float(bool(re.search(r"\b(why|how)\b", t))),
            float(bool(re.search(r"^(what is|what are|define|who)\b", t))),
            float(bool(re.search(r"\b(future|next \d+|trend|forecast|will)\b", t))),
            float(bool(re.search(r"\d", t))),
        ]
    )


class LinUCB:
    def __init__(self, arms: list[str], alpha: float = 0.6, path: str | Path | None = None, ridge: float = 1.0):
        self.arms, self.alpha = list(arms), alpha
        self.path = Path(path) if path else None
        d = len(FEATURES)
        self.A = {a: np.eye(d) * ridge for a in self.arms}
        self.b = {a: np.zeros(d) for a in self.arms}
        self.n = {a: 0 for a in self.arms}
        if self.path and self.path.exists():
            state = json.loads(self.path.read_text())
            for a in self.arms:
                if a in state:
                    self.A[a], self.b[a], self.n[a] = np.array(state[a]["A"]), np.array(state[a]["b"]), state[a]["n"]

    def _scores(self, x: np.ndarray) -> dict[str, tuple[float, float]]:
        out = {}
        for a in self.arms:
            a_inv = np.linalg.inv(self.A[a])
            theta = a_inv @ self.b[a]
            out[a] = (float(theta @ x), float(self.alpha * np.sqrt(x @ a_inv @ x)))
        return out

    def select(self, question: str) -> str:
        scores = self._scores(question_features(question))
        return max(self.arms, key=lambda a: sum(scores[a]))

    def predict(self, question: str) -> dict[str, float]:
        return {a: round(m, 4) for a, (m, _) in self._scores(question_features(question)).items()}

    def update(self, question: str, arm: str, reward: float) -> None:
        x = question_features(question)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.n[arm] += 1
        self.save()

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({a: {"A": self.A[a].tolist(), "b": self.b[a].tolist(), "n": self.n[a]} for a in self.arms})
            )
