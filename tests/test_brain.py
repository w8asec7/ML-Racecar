"""Neural-network plumbing: flatten/unflatten and bounded outputs."""

import numpy as np

from brain import Brain, N_PARAMS, flatten, unflatten


def test_flatten_roundtrip():
    b = Brain.random(np.random.default_rng(1))
    b2 = unflatten(flatten(b))
    for a, c in zip((b.w1, b.b1, b.w2, b.b2), (b2.w1, b2.b1, b2.w2, b2.b2)):
        assert np.array_equal(a, c)


def test_flatten_length_matches_n_params():
    b = Brain.random(np.random.default_rng(2))
    assert len(flatten(b)) == N_PARAMS


def test_act_outputs_bounded():
    b = Brain.random(np.random.default_rng(3))
    rng = np.random.default_rng(4)
    for _ in range(50):
        steer, throttle = b.act(rng.uniform(0, 1, 6))
        assert -1.0 <= steer <= 1.0
        assert -1.0 <= throttle <= 1.0
