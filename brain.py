"""Tiny neural network (numpy MLP) + single-car evolution strategy.

One car learns continuously: each lap attempt drives with a slightly mutated
copy of the best brain so far. If the attempt scores better, the mutation is
kept. This is a (1+1) evolution strategy with adaptive mutation size.
"""

import numpy as np

N_INPUTS = 6    # 5 ray sensors + speed
N_HIDDEN = 10
N_OUTPUTS = 2   # steer, throttle


class Brain:
    def __init__(self, w1, b1, w2, b2):
        self.w1, self.b1, self.w2, self.b2 = w1, b1, w2, b2

    @classmethod
    def random(cls, rng):
        return cls(
            rng.normal(0, 0.8, (N_INPUTS, N_HIDDEN)),
            rng.normal(0, 0.5, N_HIDDEN),
            rng.normal(0, 0.8, (N_HIDDEN, N_OUTPUTS)),
            rng.normal(0, 0.5, N_OUTPUTS),
        )

    def act(self, inputs):
        """Returns (steer, throttle), each in [-1, 1]."""
        h = np.tanh(inputs @ self.w1 + self.b1)
        out = np.tanh(h @ self.w2 + self.b2)
        return out[0], out[1]

    def copy(self):
        return Brain(self.w1.copy(), self.b1.copy(), self.w2.copy(), self.b2.copy())

    def perturbed(self, rng, sigma):
        """A mutated copy: gaussian noise on a random subset of weights."""
        child = self.copy()
        for arr in (child.w1, child.b1, child.w2, child.b2):
            mask = rng.random(arr.shape) < 0.3
            arr[mask] += rng.normal(0, sigma, arr.shape)[mask]
        return child

    def save(self, path):
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["w1"], d["b1"], d["w2"], d["b2"])


class Learner:
    """(1+1)-ES bookkeeping: proposes candidate brains, adopts improvements."""

    SIGMA_MIN, SIGMA_MAX = 0.03, 0.6

    def __init__(self, rng, best=None):
        self.rng = rng
        self.best = best if best is not None else Brain.random(rng)
        self.best_score = -np.inf
        self.sigma = 0.35
        self.attempts = 0
        self.adoptions = 0
        self.candidate = self.best.copy()  # first attempt: evaluate the baseline

    def next_candidate(self):
        self.candidate = self.best.perturbed(self.rng, self.sigma)
        return self.candidate

    def report(self, score):
        """Score the attempt just finished. Returns True if the mutation was kept."""
        self.attempts += 1
        if score > self.best_score:
            self.best_score = score
            self.best = self.candidate.copy()
            self.adoptions += 1
            self.sigma = max(self.SIGMA_MIN, self.sigma * 0.85)
            return True
        self.sigma = min(self.SIGMA_MAX, self.sigma * 1.03)
        return False


def flatten(brain):
    """All 92 weights as one flat vector (for vector-space learners)."""
    return np.concatenate([brain.w1.ravel(), brain.b1,
                           brain.w2.ravel(), brain.b2])


def unflatten(vec):
    """Rebuild a Brain from a flat weight vector."""
    i = 0
    w1 = vec[i:i + N_INPUTS * N_HIDDEN].reshape(N_INPUTS, N_HIDDEN); i += N_INPUTS * N_HIDDEN
    b1 = vec[i:i + N_HIDDEN]; i += N_HIDDEN
    w2 = vec[i:i + N_HIDDEN * N_OUTPUTS].reshape(N_HIDDEN, N_OUTPUTS); i += N_HIDDEN * N_OUTPUTS
    b2 = vec[i:i + N_OUTPUTS]
    return Brain(w1.copy(), b1.copy(), w2.copy(), b2.copy())


N_PARAMS = N_INPUTS * N_HIDDEN + N_HIDDEN + N_HIDDEN * N_OUTPUTS + N_OUTPUTS
