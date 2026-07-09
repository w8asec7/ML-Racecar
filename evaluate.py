"""Generalization study: train each method on one track, then evaluate its
deployed (greedy, exploration-off) policy on BOTH the training track and a
held-out track it never saw. The gap between the two measures overfitting.

    python evaluate.py                               # train nordschleife, test bahrain
    python evaluate.py --train bahrain --test nordschleife-mini
    python evaluate.py --seeds 8 --attempts 400

Writes results/generalization.png and results/generalization.txt
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import Recorder
from car import Car, DT
from methods import METHODS, METHOD_ORDER
from track import Track, DEFAULT_TRACK, TRACK_SPECS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
EVAL_MAX_TIME = 90.0   # sim-seconds allowed to complete one evaluation lap
EVAL_IDLE = 12.0

COLORS = {"baseline": "#5a5f68", "shaped": "#5ec27a",
          "antithetic": "#5aa0e0", "reinforce": "#e0a03c"}


def evaluate_policy(policy, track):
    """Drive one lap greedily. Returns lap time, or None if it never finishes."""
    car = Car(track)
    t = 0.0
    while t < EVAL_MAX_TIME:
        car.step(*policy(car.sense()))
        t += DT
        if car.lap_time is not None:
            return car.lap_time
        if car.idle_time > EVAL_IDLE:
            return None
    return None


def run_one(task):
    """Train on `train_id`, then greedily evaluate on train and test tracks."""
    method, seed, attempts, train_id, test_id = task
    train_track = Track(train_id)
    trainer = METHODS[method](train_track, Recorder(), seed=seed, benchmark=True)
    while trainer.stats.attempts < attempts:
        trainer.step()
    policy = trainer.greedy_policy()
    lap_train = evaluate_policy(policy, train_track)
    lap_test = evaluate_policy(policy, Track(test_id))
    return method, seed, lap_train, lap_test


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default=DEFAULT_TRACK, choices=list(TRACK_SPECS))
    parser.add_argument("--test", default="bahrain", choices=list(TRACK_SPECS))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--attempts", type=int, default=600)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    tasks = [(m, s, args.attempts, args.train, args.test)
             for m in METHOD_ORDER for s in range(args.seeds)]
    print(f"Training on '{args.train}', evaluating held-out on '{args.test}'")
    print(f"{len(tasks)} runs ({len(METHOD_ORDER)} methods x {args.seeds} seeds)...\n")

    raw = {m: {"train": [], "test": []} for m in METHOD_ORDER}
    t0 = time.perf_counter()
    done = 0
    with Pool(processes=args.workers) as pool:
        for method, seed, lap_train, lap_test in pool.imap_unordered(run_one, tasks):
            raw[method]["train"].append(lap_train)
            raw[method]["test"].append(lap_test)
            done += 1
            print(f"  [{done:3d}/{len(tasks)}] {method:11s} seed {seed:2d}"
                  f"   train {lap_train and round(lap_train,1)}"
                  f"   held-out {lap_test and round(lap_test,1)}", flush=True)

    # ---------------- aggregate ----------------
    summary = []
    for m in METHOD_ORDER:
        tr, te = raw[m]["train"], raw[m]["test"]
        summary.append({
            "method": m,
            "train_lap": med(tr),
            "test_lap": med(te),
            "train_finish_%": 100.0 * sum(x is not None for x in tr) / len(tr),
            "test_finish_%": 100.0 * sum(x is not None for x in te) / len(te),
        })

    # ---------------- figure ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"Generalization: trained on {args.train}, evaluated on held-out "
                 f"{args.test}  ({args.seeds} seeds)", fontsize=13, fontweight="bold")

    x = np.arange(len(METHOD_ORDER))
    w = 0.38
    train_laps = [s["train_lap"] or 0 for s in summary]
    test_laps = [s["test_lap"] or 0 for s in summary]
    colors = [COLORS[m] for m in METHOD_ORDER]
    ax1.bar(x - w / 2, train_laps, w, label=f"train ({args.train})",
            color=colors, alpha=0.55, edgecolor="k", linewidth=0.5)
    ax1.bar(x + w / 2, test_laps, w, label=f"held-out ({args.test})",
            color=colors, alpha=1.0, edgecolor="k", linewidth=0.5)
    for i, s in enumerate(summary):
        if s["test_lap"] is None:
            ax1.text(i + w / 2, 1, "DNF", ha="center", va="bottom",
                     rotation=90, fontsize=9, color="crimson")
    ax1.set(title="Lap time on each track (both driven by the A-trained policy)\n"
                  "note: tracks differ in intrinsic speed — see completion rate ->",
            ylabel="median lap time (s)",
            xticks=x, xticklabels=[m for m in METHOD_ORDER])
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.25)

    test_finish = [s["test_finish_%"] for s in summary]
    ax2.bar(x, test_finish, 0.6, color=colors, edgecolor="k", linewidth=0.5)
    ax2.set(title=f"Held-out completion rate ({args.test})", ylabel="% of seeds finishing",
            ylim=(0, 105), xticks=x, xticklabels=[m for m in METHOD_ORDER])
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "generalization.png")
    fig.savefig(out, dpi=110)
    print(f"\nSaved {out}")

    # ---------------- table ----------------
    lines = [f"Generalization — train {args.train}, held-out {args.test} "
             f"({args.seeds} seeds, {args.attempts} attempts)", "",
             f"{'method':<12}{'train lap':>11}{'held-out lap':>14}"
             f"{'train fin%':>12}{'held-out fin%':>15}", "-" * 64]
    for s in summary:
        tl = f"{s['train_lap']:.2f}" if s["train_lap"] else "--"
        el = f"{s['test_lap']:.2f}" if s["test_lap"] else "--"
        lines.append(f"{s['method']:<12}{tl:>11}{el:>14}"
                     f"{s['train_finish_%']:>11.0f}%{s['test_finish_%']:>14.0f}%")
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(RESULTS_DIR, "generalization.txt"), "w") as f:
        f.write(table + "\n")
    with open(os.path.join(RESULTS_DIR, "generalization_raw.json"), "w") as f:
        json.dump(raw, f)


if __name__ == "__main__":
    main()
