"""Learning-method invariants: reproducibility, scoring, greedy policies.

Reproducibility is the property that makes the whole empirical study valid —
if a seeded run weren't deterministic, the benchmark medians would be
meaningless. These tests lock it in."""

import numpy as np
import pytest

from benchmark import Recorder
from methods import METHODS, METHOD_ORDER, make_score_progress
from track import Track


def _fingerprint(method, seed, steps=2500):
    """A deterministic summary of a seeded run: best lap + final position."""
    trainer = METHODS[method](Track(), Recorder(), seed=seed, benchmark=True)
    for _ in range(steps):
        trainer.step()
    return (trainer.stats.best,
            round(float(trainer.car.pos[0]), 6),
            round(float(trainer.car.pos[1]), 6))


@pytest.mark.parametrize("method", METHOD_ORDER)
def test_same_seed_is_reproducible(method):
    assert _fingerprint(method, 3) == _fingerprint(method, 3)


def test_different_seeds_diverge():
    # not strictly guaranteed, but a decent smoke check that the seed matters
    assert _fingerprint("shaped", 1) != _fingerprint("shaped", 2)


@pytest.mark.parametrize("method", METHOD_ORDER)
def test_greedy_policy_is_valid(method):
    trainer = METHODS[method](Track(), Recorder(), seed=0, benchmark=True)
    for _ in range(300):
        trainer.step()
    policy = trainer.greedy_policy()
    steer, throttle = policy(trainer.car.sense())
    assert np.isfinite(steer) and np.isfinite(throttle)


def test_completed_lap_always_beats_unfinished():
    """The scoring guarantee: any finished lap outranks any amount of
    incomplete progress (so the learner always prefers finishing)."""
    length = 3000.0
    score = make_score_progress(length)
    finished = score(26, 0, length, lap_time=20.0)
    almost = score(25, 0, 0.99 * length, lap_time=None)
    assert finished > almost
