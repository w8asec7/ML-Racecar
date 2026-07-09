"""Empirical study: run every training method across many seeds and log the
learning curve of each run, so we can compare methods with proper statistics
(median + spread) instead of trusting a single noisy run.

    python benchmark.py                      # 20 seeds, 600 attempts each
    python benchmark.py --seeds 8 --attempts 400
    python benchmark.py --workers 4          # limit parallelism

Writes results/benchmark_data.json; plot it with:  python plot_results.py
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

from methods import METHODS, METHOD_ORDER
from track import Track, DEFAULT_TRACK, TRACK_SPECS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_FILE = os.path.join(RESULTS_DIR, "benchmark_data.json")


class Recorder:
    """Stand-in for Stats during a benchmark run: keeps everything in memory
    and records the learning curve as (attempt, cpu_seconds, best_lap_so_far).
    best_lap is None until the car completes its first lap."""

    def __init__(self):
        self.attempts = 0
        self.best = None
        self.t0 = time.process_time()
        self.curve = []  # rows: [attempt, cpu_seconds, best_lap_or_None]

    def record_attempt(self, key, lap_time):
        self.attempts += 1
        is_record = False
        if lap_time is not None and (self.best is None or lap_time < self.best):
            self.best = lap_time
            is_record = True
        cpu = time.process_time() - self.t0
        self.curve.append([self.attempts, round(cpu, 4),
                           round(self.best, 4) if self.best is not None else None])
        return is_record


def run_one(task):
    """One hermetic run: (method_key, seed, budget, track_id) -> (key, seed, curve)."""
    method_key, seed, budget, track_id = task
    track = Track(track_id)
    rec = Recorder()
    trainer = METHODS[method_key](track, rec, seed=seed, benchmark=True)
    while rec.attempts < budget:
        trainer.step()
    return method_key, seed, rec.curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20, help="runs per method")
    parser.add_argument("--attempts", type=int, default=600, help="budget per run")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes")
    parser.add_argument("--methods", nargs="+", default=METHOD_ORDER, choices=METHOD_ORDER)
    parser.add_argument("--track", default=DEFAULT_TRACK, choices=list(TRACK_SPECS))
    args = parser.parse_args()

    seeds = list(range(args.seeds))
    tasks = [(m, s, args.attempts, args.track) for m in args.methods for s in seeds]
    total = len(tasks)
    print(f"Running {total} runs "
          f"({len(args.methods)} methods x {args.seeds} seeds x {args.attempts} attempts)"
          f" on {args.workers or os.cpu_count()} workers...\n")

    results = {m: [None] * args.seeds for m in args.methods}
    t0 = time.perf_counter()
    done = 0
    with Pool(processes=args.workers) as pool:
        for method_key, seed, curve in pool.imap_unordered(run_one, tasks):
            results[method_key][seed] = curve
            done += 1
            elapsed = time.perf_counter() - t0
            eta = elapsed / done * (total - done)
            print(f"  [{done:3d}/{total}] {method_key:11s} seed {seed:2d} done"
                  f"   elapsed {elapsed:5.0f}s   eta {eta:5.0f}s", flush=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(DATA_FILE, "w") as f:
        json.dump({"track": args.track, "budget_attempts": args.attempts,
                   "seeds": seeds, "methods": args.methods, "runs": results}, f)
    print(f"\nSaved {DATA_FILE}  ({os.path.getsize(DATA_FILE) // 1024} KB)")
    print("Now run:  python plot_results.py")


if __name__ == "__main__":
    main()
