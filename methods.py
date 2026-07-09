"""Four training methods, each attacking a different efficiency bottleneck.

[1] baseline    (1+1)-ES, checkpoint score      — the original
[2] shaped      (1+1)-ES, continuous progress   — better SIGNAL per attempt
[3] antithetic  mirrored-pair ES, shaped score  — better SEARCH per attempt
[4] reinforce   policy gradient RL              — credit per TIMESTEP

All four drive the same car, sensors, and physics. Only the learning differs.
"""

import os

import numpy as np

from brain import Brain, Learner, flatten, unflatten, N_PARAMS
from car import Car, DT

IDLE_LIMIT = 12.0           # seconds without a checkpoint -> stuck, respawn
ATTEMPT_TIME_LIMIT = 120.0  # sim-seconds before an attempt is cut off


# ---------------------------------------------------------------- scoring

def score_checkpoint(cp, crashes, progress, lap_time):
    """Baseline signal: 26 coarse steps. Ties are common between attempts."""
    if lap_time is not None:
        return 5000.0 - lap_time * 50.0 - crashes * 5.0
    return cp * 40.0 - crashes * 5.0


def make_score_progress(track_length):
    """Shaped signal: every pixel of progress moves the score."""
    lap_floor = track_length + 200.0  # any lap always beats any non-lap

    def score(cp, crashes, progress, lap_time):
        if lap_time is not None:
            return max(lap_floor, 6000.0 - lap_time * 50.0) - crashes * 5.0
        return progress - crashes * 5.0
    return score


# ---------------------------------------------------------------- base

class BaseTrainer:
    """One continuously-driving car; subclasses define how it learns."""

    key = "?"
    label = "?"

    def __init__(self, track, stats, seed=None, benchmark=False):
        self.track = track
        self.stats = stats
        self.rng = np.random.default_rng(seed)
        # benchmark mode: hermetic run (no loading/saving brains to disk) so
        # every seed starts truly from scratch — a clean, reproducible trial
        self.benchmark = benchmark
        self.car = Car(track)
        self.attempt_time = 0.0
        self.last_lap = None
        self.last_cp = 0
        self.last_score = None
        self.last_kept = False

    def brain_file(self):
        return os.path.join(os.path.dirname(__file__),
                            f"best_brain_{self.track.id}_{self.key}.npz")

    # subclasses implement: act(obs), learn(score, lap_time), driver()
    def on_step(self, obs, crashed):
        pass

    def hud_info(self):
        return ""

    def step(self):
        """One physics step. Returns 'lap', 'stuck', or None."""
        car = self.car
        obs = car.sense()
        steer, throttle = self.act(obs)
        crashes_before = car.crashes
        car.step(steer, throttle)
        self.attempt_time += DT
        self.on_step(obs, crashed=car.crashes > crashes_before)

        if car.lap_time is not None:
            self._finish(car.lap_time)
            return "lap"
        if car.idle_time > IDLE_LIMIT or self.attempt_time > ATTEMPT_TIME_LIMIT:
            self._finish(None)
            car.respawn()
            self.on_respawn()
            return "stuck"
        return None

    def on_respawn(self):
        pass

    def _finish(self, lap_time):
        car = self.car
        if lap_time is not None:  # counters were reset by start_new_lap
            cp = self.track.n_checkpoints - 1
            crashes = car.last_lap_crashes
            progress = self.track.length
        else:
            cp, crashes, progress = car.cp_count, car.crashes, car.progress_px
        score = self.score(cp, crashes, progress, lap_time)

        driver = self.driver()  # the brain that actually drove this attempt
        self.last_kept = self.learn(score, lap_time)
        if self.stats.record_attempt(self.key, lap_time) and not self.benchmark:
            driver.save(self.brain_file())

        self.last_lap, self.last_cp, self.last_score = lap_time, cp, score
        self.attempt_time = 0.0


# ---------------------------------------------------------------- 1 + 2

class BaselineES(BaseTrainer):
    key = "baseline"
    label = "Baseline ES (checkpoint score)"

    def __init__(self, track, stats, seed=None, benchmark=False):
        super().__init__(track, stats, seed, benchmark)
        seed_brain = None
        if not benchmark and os.path.exists(self.brain_file()):
            seed_brain = Brain.load(self.brain_file())
        self.learner = Learner(self.rng, seed_brain)
        self.score = score_checkpoint

    def act(self, obs):
        return self.learner.candidate.act(obs)

    def driver(self):
        return self.learner.candidate

    def learn(self, score, lap_time):
        kept = self.learner.report(score)
        self.learner.next_candidate()
        return kept

    def greedy_policy(self):
        """The deployed policy: the best brain, driven deterministically."""
        best = self.learner.best
        return lambda obs: best.act(obs)

    def hud_info(self):
        return f"exploration {self.learner.sigma:.2f}"


class ShapedES(BaselineES):
    key = "shaped"
    label = "Shaped reward ES (continuous progress)"

    def __init__(self, track, stats, seed=None, benchmark=False):
        super().__init__(track, stats, seed, benchmark)
        self.score = make_score_progress(track.length)


# ---------------------------------------------------------------- 3

class AntitheticES(BaseTrainer):
    """Mirrored sampling: try each noise vector in both directions (+eps, -eps),
    then step the weights toward whichever side scored higher — a
    finite-difference gradient estimate instead of accept/reject.
    Uses the shaped score (methods compose: signal + search)."""

    key = "antithetic"
    label = "Antithetic ES (mirrored pairs, shaped score)"
    K = 3          # noise pairs per update (= 6 attempts)
    SIGMA = 0.2
    LR = 0.2

    def __init__(self, track, stats, seed=None, benchmark=False):
        super().__init__(track, stats, seed, benchmark)
        self.score = make_score_progress(track.length)
        if not benchmark and os.path.exists(self.brain_file()):
            self.theta = flatten(Brain.load(self.brain_file()))
        else:
            self.theta = flatten(Brain.random(self.rng))
        self.updates = 0
        self._new_batch()

    def _new_batch(self):
        self._eps = [self.rng.normal(0, self.SIGMA, N_PARAMS) for _ in range(self.K)]
        self._scores = []                      # filled in +,-,+,-,... order
        self._queue = [(i, s) for i in range(self.K) for s in (+1, -1)]
        self._set_candidate()

    def _set_candidate(self):
        i, sign = self._queue[len(self._scores)]
        self.candidate = unflatten(self.theta + sign * self._eps[i])

    def act(self, obs):
        return self.candidate.act(obs)

    def driver(self):
        return self.candidate

    def learn(self, score, lap_time):
        self._scores.append(score)
        if len(self._scores) < 2 * self.K:
            self._set_candidate()
            return False
        # Batch complete: standardized fitness-weighted gradient step
        s = np.array(self._scores, dtype=float)
        s = (s - s.mean()) / (s.std() + 1e-8)
        grad = np.zeros(N_PARAMS)
        for i in range(self.K):
            grad += 0.5 * (s[2 * i] - s[2 * i + 1]) * self._eps[i]
        self.theta += self.LR * grad / self.K
        self.updates += 1
        self._new_batch()
        return True  # "kept" = an update was applied

    def greedy_policy(self):
        """Deployed policy is the learned mean theta, not a noisy sample."""
        brain = unflatten(self.theta)
        return lambda obs: brain.act(obs)

    def hud_info(self):
        return (f"pair eval {len(self._scores) + 1}/{2 * self.K}"
                f"   updates {self.updates}")


# ---------------------------------------------------------------- 4

class Reinforce(BaseTrainer):
    """REINFORCE policy gradient: every timestep gets a reward (progress made,
    crash penalties), and each action is reinforced by the discounted return
    that followed it — per-step credit assignment instead of per-lap."""

    key = "reinforce"
    label = "REINFORCE (policy gradient RL)"
    ACTIONS = [(s, t) for s in (-1.0, 0.0, 1.0) for t in (1.0, 0.0)]
    N_H = 16
    GAMMA = 0.99
    LR = 0.02
    ENTROPY = 0.01
    CLIP = 5.0

    def __init__(self, track, stats, seed=None, benchmark=False):
        super().__init__(track, stats, seed, benchmark)
        self.score = make_score_progress(track.length)  # for the table only
        n_in, n_h, n_a = 6, self.N_H, len(self.ACTIONS)
        self.w1 = self.rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_h))
        self.b1 = np.zeros(n_h)
        self.w2 = self.rng.normal(0, 1 / np.sqrt(n_h), (n_h, n_a))
        self.b2 = np.zeros(n_a)
        if not benchmark:
            self._load()
        self.episodes = 0
        self._buf = []  # (obs, hidden, probs, action, reward) per step
        self._prev_progress = self.car.total_progress

    # -- persistence (shapes differ from Brain, so handle it here)
    def save(self, path):
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    def driver(self):
        return self

    def _load(self):
        if os.path.exists(self.brain_file()):
            d = np.load(self.brain_file())
            if d["w1"].shape == self.w1.shape and d["w2"].shape == self.w2.shape:
                self.w1, self.b1 = d["w1"], d["b1"]
                self.w2, self.b2 = d["w2"], d["b2"]

    # -- policy
    def act(self, obs):
        h = np.tanh(obs @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        a = self.rng.choice(len(p), p=p)
        self._pending = (obs, h, p, a)
        return self.ACTIONS[a]

    def on_step(self, obs, crashed):
        car = self.car
        reward = (car.total_progress - self._prev_progress) * 0.05
        self._prev_progress = car.total_progress
        reward -= 0.002                      # tick of impatience
        if crashed:
            reward -= 3.0
        if car.lap_time is not None:
            reward += 30.0
        self._buf.append((*self._pending, reward))

    def on_respawn(self):
        self._prev_progress = self.car.total_progress = (
            self.car.laps_done * self.track.length)

    def learn(self, score, lap_time):
        buf = self._buf
        self._buf = []
        self.episodes += 1
        T = len(buf)
        if T < 2:
            return False

        X = np.array([b[0] for b in buf])
        H = np.array([b[1] for b in buf])
        P = np.array([b[2] for b in buf])
        A = np.array([b[3] for b in buf])
        R = np.array([b[4] for b in buf])

        # Discounted returns, standardized as the advantage signal
        G = np.empty(T)
        acc = 0.0
        for t in range(T - 1, -1, -1):
            acc = R[t] + self.GAMMA * acc
            G[t] = acc
        G = (G - G.mean()) / (G.std() + 1e-8)

        # Policy-gradient backprop:  loss = -log pi(a|s) * G  - beta * entropy
        dZ = P.copy()
        dZ[np.arange(T), A] -= 1.0
        dZ *= G[:, None]
        logP = np.log(P + 1e-9)
        ent = -(P * logP).sum(axis=1)
        dZ += self.ENTROPY * P * (logP + ent[:, None])
        dZ /= T

        # macOS Accelerate BLAS sets spurious FP flags inside big matmuls,
        # so silence flags here and verify the results are finite instead
        with np.errstate(all="ignore"):
            dW2 = H.T @ dZ
            db2 = dZ.sum(axis=0)
            dH = (dZ @ self.w2.T) * (1.0 - H ** 2)
            dW1 = X.T @ dH
            db1 = dH.sum(axis=0)
            norm = np.sqrt(sum((g ** 2).sum() for g in (dW1, db1, dW2, db2)))
        if not np.isfinite(norm):
            return False  # blown-up episode: skip the update entirely
        if norm > self.CLIP:
            scale = self.CLIP / norm
            dW1, db1, dW2, db2 = (g * scale for g in (dW1, db1, dW2, db2))

        self.w1 -= self.LR * dW1
        self.b1 -= self.LR * db1
        self.w2 -= self.LR * dW2
        self.b2 -= self.LR * db2
        return True  # every episode updates the policy

    def greedy_policy(self):
        """Exploration OFF: take the most-likely action (argmax) instead of
        sampling. This is how a trained RL policy is actually deployed."""
        w1, b1, w2, b2, actions = self.w1, self.b1, self.w2, self.b2, self.ACTIONS

        def policy(obs):
            h = np.tanh(obs @ w1 + b1)
            return actions[int(np.argmax(h @ w2 + b2))]
        return policy

    def hud_info(self):
        return f"episodes {self.episodes}   steps buffered {len(self._buf)}"


METHODS = {
    "baseline": BaselineES,
    "shaped": ShapedES,
    "antithetic": AntitheticES,
    "reinforce": Reinforce,
}
METHOD_ORDER = list(METHODS)
