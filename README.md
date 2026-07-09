# AI Race Car — Nordschleife

<!-- Activate once pushed to GitHub: replace OWNER/REPO with your path. -->
![tests](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)

A machine-learning racing game: **you drive a lap to set the benchmark, then a
single AI car learns lap after lap — live, in front of you — until it beats
your time.**

Two circuits are included — a compact Nürburgring Nordschleife and a Bahrain
(Sakhir) layout — with named corners. Walls bounce: hitting one costs most of
your speed, but never ends the run, for you or the AI.

## Run it

```bash
python3 main.py                     # Nordschleife (default)
python3 main.py --track bahrain     # Bahrain
```

Requires `pygame`, `numpy`, and `matplotlib` (for the study plots).

- **[D] Drive mode** — arrows or WASD. Your best lap is saved as the benchmark
  the AI has to beat. `R` teleports back to the start line.
- **[1]–[4] Train modes** — one car drives and learns continuously, using the
  method you picked. Press `F` to cycle simulation speed (1x / 10x / 40x / 200x).
  The menu shows an empirical comparison table of all four methods.

Train without graphics (prints one line per attempt):

```bash
python3 main.py --headless --method shaped
python3 main.py --headless --method reinforce --target 18
```

## The four training methods (`methods.py`)

Each attacks a **different efficiency bottleneck**. Same car, same 5 raycast
sensors + speed, same physics — only the learning differs.

| # | Method | Efficiency type | Idea |
|---|---|---|---|
| 1 | Baseline ES | (the reference) | (1+1) hill climbing: mutate the best brain, keep the mutation if the lap scored better. Score = checkpoints passed (26 coarse steps). |
| 2 | Shaped reward ES | **signal** per attempt | Same learner, but score = continuous distance along the centerline. Every pixel of progress is visible to the learner, so far fewer comparisons are ties. |
| 3 | Antithetic ES | **search** per attempt | Try each noise vector in both directions (+ε and −ε), then step the weights toward the better side — a finite-difference gradient estimate instead of accept/reject. Uses the shaped score (signal + search compose). |
| 4 | REINFORCE | **credit** per timestep | Real RL: every timestep gets a reward (progress that step, crash penalty), and each action is reinforced by the discounted return that followed it. Hand-written softmax policy + backprop in numpy. |

Notes for fair comparison:

- Methods differ in what "one attempt" buys them: antithetic needs 6 attempts
  per weight update; REINFORCE updates after every episode but from much
  noisier per-step signals. Compare on **cpu time** as well as attempts.
- Single runs are almost meaningless — variance between runs of the *same*
  method is huge. Repeat runs before concluding anything.
- Progress along the track is measured monotonically (projection onto the
  centerline that can only advance), so oscillating back and forth can't farm
  reward.

## Shared mechanics

- A lap ends at the finish line; the car keeps rolling straight into the next
  attempt. Only if it gets hopelessly stuck (no checkpoint for 12s) does it
  respawn at the start. Walls bounce; crashes cost speed and score, not the run.
- The mutation size (`exploration` in the HUD, ES methods) adapts: it shrinks
  when improvements land and grows when progress stalls.

Laps only count when the car **physically crosses the finish line** after
passing every checkpoint, and the crossing time is interpolated within the
frame, so lap times are exact.

## Empirical study — comparing the methods properly

A single training run is almost meaningless: with the same settings, one run
can beat a target in 17 attempts and the next take 247. So the project ships a
**benchmark harness** that runs every method across many random seeds and
compares them with statistics, not vibes.

```bash
python benchmark.py                 # 20 seeds x 4 methods x 600 attempts (parallel)
python benchmark.py --seeds 8 --attempts 400
python plot_results.py              # -> results/comparison.png + summary.txt
```

- Each run is **hermetic and seeded**: fresh RNG, no loading the saved champion
  brains, so every trial genuinely learns from scratch and is reproducible.
- Runs are parallelized across CPU cores; the raw learning curves are saved to
  `results/benchmark_data.json` so plotting is decoupled from the (slow) runs.
- The figure has three panels: **best lap vs attempts** and **best lap vs CPU
  time** (each a median line with a 25–75% interquartile band across seeds),
  plus **success rate** (fraction of seeds that have completed any lap yet).
  Two x-axes matter because methods differ in cost per attempt — REINFORCE does
  far more compute per attempt than the ES methods.

What the study shows on this track (20 seeds, 600 attempts each):

| method | median best lap | median CPU | notes |
|---|---|---|---|
| baseline ES | **9.67s** | 50s | ties for fastest, cheapest |
| shaped ES | **9.67s** | 54s | matches baseline here |
| antithetic ES | 11.96s | 64s | slower to converge, still improving at 600 |
| REINFORCE | 28.27s | 102s | worst lap, 2× the compute, widest variance |

Two findings worth writing up:

1. **Shaped reward does *not* beat baseline here** — they tie at 9.67s, and
   baseline is even marginally ahead early. On this wide, forgiving track the
   coarse checkpoint signal isn't the bottleneck, so shaping the reward changes
   little. On a narrow track (where the car can't fluke laps) shaping matters a
   lot. Reward shaping helps exactly when the reward is what's blocking learning
   — not always.
2. **The CPU axis changes the ranking's severity.** REINFORCE isn't just slower
   per attempt; it burns ~2× the compute to reach a *worse* lap, because it does
   a full backprop update every episode and its stochastic policy wanders more.
   Measuring "attempts" alone would understate this.

## Generalization study — does the AI learn to *drive*, or to *memorize*?

A policy that only memorized the training track would fail on any other. This
study trains each method on one circuit, then evaluates its **deployed**
policy — greedy, exploration turned off — on a **held-out** circuit it never
saw during training.

```bash
python evaluate.py                                    # train Nordschleife, test Bahrain
python evaluate.py --train bahrain --test nordschleife-mini
```

Produces `results/generalization.png` and `.txt`: median lap time on each
track plus, crucially, the **held-out completion rate** (what fraction of
trained policies can finish the unseen track at all). Completion rate is the
honest metric — the two tracks have different intrinsic lap times, so absolute
times don't compare directly.

The design choices that make this a real ML experiment:

- **Greedy evaluation.** REINFORCE trains with a *stochastic* policy (it samples
  actions to explore); at deploy time you take the most-likely action instead.
  ES champions are already deterministic. Evaluating with exploration off is how
  RL policies are actually judged, and it's why "training performance" and
  "deployed performance" are different measurements.
- **Held-out track.** The test circuit is never seen during training, so a high
  completion rate is evidence the policy learned a *reactive* skill (respond to
  what the raycast sensors see) rather than memorizing one track's geometry.
  This is exactly why the sensor design matters: a policy fed absolute (x, y)
  position instead of relative ray distances would overfit and fail to transfer.

## Tests

The simulation is fully deterministic, which makes it cheap to test. The suite
(`tests/`, run with `pytest`) covers geometry invariants (no track pinches or
self-intersections — this auto-catches broken track edits), lap-timing logic,
reward monotonicity, and **seeded reproducibility** (the property that makes the
empirical studies valid). It depends only on numpy — no display needed — and
runs in ~2s. CI runs it on every push (`.github/workflows/ci.yml`).

```bash
pip install pytest
pytest
```

## Files & persistence

| File | What it is |
|---|---|
| `main.py` | Game loop, menu + comparison table, drive/train modes, HUD |
| `methods.py` | The four training methods, scoring, and greedy eval policies |
| `benchmark.py` | Multi-seed parallel study runner (`results/benchmark_data.json`) |
| `plot_results.py` | Aggregates + plots the study (`results/comparison.png`) |
| `evaluate.py` | Generalization study: train on one track, test on a held-out one |
| `track.py` | Track specs (Nordschleife + Bahrain), walls, raycasting, finish line |
| `car.py` | Car physics, wall bouncing, sensors, lap timing, progress measure |
| `brain.py` | Neural network + (1+1) evolution strategy core |
| `stats.py` | Per-method persistent stats (`stats.json`) |
| `stats.json` | Your best lap + per-method attempts/laps/best/CPU (auto-created) |
| `best_brain_<track>_<method>.npz` | Best weights per method — training resumes from them (auto-created) |
| `tests/` | pytest suite (geometry, physics, reproducibility) |
| `requirements.txt` | Pinned dependencies |

Delete `stats.json` and the `best_brain_*.npz` files to wipe all progress.
Stats are per-track: changing the track layout resets them automatically.
