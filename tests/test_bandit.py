import random

from citewise.feedback.bandit import STRATEGIES, UCBBandit
from citewise.main import simulate


def test_tries_every_arm_first():
    b = UCBBandit(["a", "b", "c"], seed=0)
    seen = set()
    for _ in range(3):
        arm = b.select()
        seen.add(arm)
        b.update(arm, 0.5)
    assert seen == {"a", "b", "c"}


def test_incremental_mean():
    b = UCBBandit(["a"])
    for r in (1.0, 0.0, 0.5):
        b.update("a", r)
    assert b.stats()["a"] == {"n": 3, "mean": 0.5}


def test_converges_to_best_arm():
    rng = random.Random(1)
    means = {"a": 0.3, "b": 0.8, "c": 0.5}
    b = UCBBandit(list(means), seed=1)
    for _ in range(500):
        arm = b.select()
        b.update(arm, rng.gauss(means[arm], 0.1))
    assert b.best() == "b"
    assert b.counts["b"] > 0.7 * 500


def test_state_persists(tmp_path):
    path = tmp_path / "bandit.json"
    b = UCBBandit(list(STRATEGIES), path=path)
    b.update("thorough", 0.9)
    assert UCBBandit(list(STRATEGIES), path=path).stats()["thorough"] == {"n": 1, "mean": 0.9}


def test_simulation_finds_best_strategy(tmp_path):
    res = simulate(runs=300, out=str(tmp_path / "sim.png"))
    assert res["best"] == "balanced" and (tmp_path / "sim.png").exists()
