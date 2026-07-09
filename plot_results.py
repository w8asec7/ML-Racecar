"""Read results/benchmark_data.json and produce the comparison figure + table.

Aggregates each method's runs across seeds with a median line and an
interquartile (25-75%) band — the band is the point: it shows how much a
single run is worth trusting.

    python plot_results.py
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from methods import METHODS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
DATA_FILE = os.path.join(RESULTS_DIR, "benchmark_data.json")

COLORS = {"baseline": "#5a5f68", "shaped": "#5ec27a",
          "antithetic": "#5aa0e0", "reinforce": "#e0a03c"}
# baseline dashed so it stays visible when it overlaps shaped (they often do)
STYLES = {"baseline": (2, (5, 3))}


def curve_to_arrays(curve):
    """(attempt, cpu, best_or_None) rows -> attempts, cpu, best (NaN for None)."""
    a = np.array([r[0] for r in curve], dtype=float)
    c = np.array([r[1] for r in curve], dtype=float)
    b = np.array([r[2] if r[2] is not None else np.nan for r in curve], dtype=float)
    return a, c, b


def resample_hold(times, vals, grid):
    """Step-interpolate: value at the last sample with time <= grid point.
    Holds the final value beyond the run's end (best-so-far can't get worse)."""
    idx = np.searchsorted(times, grid, side="right") - 1
    out = np.full(len(grid), np.nan)
    ok = idx >= 0
    out[ok] = vals[idx[ok]]
    return out


def aggregate(arr):
    """arr[n_seeds, n_points] -> (median, p25, p75) ignoring NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, axis=0)
        p25 = np.nanpercentile(arr, 25, axis=0)
        p75 = np.nanpercentile(arr, 75, axis=0)
    return med, p25, p75


def main():
    if not os.path.exists(DATA_FILE):
        raise SystemExit("No results yet — run:  python benchmark.py")
    with open(DATA_FILE) as f:
        data = json.load(f)

    methods = data["methods"]
    budget = data["budget_attempts"]
    n_seeds = len(data["seeds"])
    attempts_grid = np.arange(1, budget + 1)

    # Common CPU grid spans the slowest run so every method is comparable
    max_cpu = max(curve[-1][1] for m in methods for curve in data["runs"][m])
    cpu_grid = np.linspace(0, max_cpu, 240)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(f"Training-method comparison — {data['track']}   "
                 f"({n_seeds} seeds/method, {budget} attempts/run)",
                 fontsize=14, fontweight="bold")

    summary = []
    for m in methods:
        color = COLORS.get(m, None)
        ls = STYLES.get(m, "solid")
        zorder = 5 if m == "baseline" else 3  # dashed baseline rides on top
        label = METHODS[m].label
        best_by_attempt = np.full((n_seeds, budget), np.nan)
        best_by_cpu = np.full((n_seeds, len(cpu_grid)), np.nan)
        first_lap, best_final, cpu_total = [], [], []

        for s, curve in enumerate(data["runs"][m]):
            a, c, b = curve_to_arrays(curve)
            best_by_attempt[s, :len(b)] = b
            best_by_cpu[s] = resample_hold(c, b, cpu_grid)
            cpu_total.append(c[-1])
            finished = np.where(np.isfinite(b))[0]
            if len(finished):
                first_lap.append(int(a[finished[0]]))
                best_final.append(float(b[finished[-1]]))

        # Panel 1: best lap vs attempts
        med, p25, p75 = aggregate(best_by_attempt)
        axes[0].plot(attempts_grid, med, color=color, label=label, lw=2,
                     linestyle=ls, zorder=zorder)
        axes[0].fill_between(attempts_grid, p25, p75, color=color, alpha=0.18)

        # Panel 2: best lap vs CPU seconds (the "timings" view)
        med, p25, p75 = aggregate(best_by_cpu)
        axes[1].plot(cpu_grid, med, color=color, lw=2, linestyle=ls, zorder=zorder)
        axes[1].fill_between(cpu_grid, p25, p75, color=color, alpha=0.18)

        # Panel 3: success rate (fraction of seeds that have completed a lap)
        success = np.isfinite(best_by_attempt).mean(axis=0)
        axes[2].plot(attempts_grid, success * 100, color=color, lw=2,
                     linestyle=ls, zorder=zorder)

        summary.append({
            "method": m,
            "success_%": 100.0 * len(best_final) / n_seeds,
            "first_lap": int(np.median(first_lap)) if first_lap else None,
            "best_lap": float(np.median(best_final)) if best_final else None,
            "cpu_s": float(np.median(cpu_total)),
        })

    axes[0].set(title="Best lap so far vs attempts", xlabel="attempts",
                ylabel="best lap time (s)  —  lower is better")
    axes[0].legend(fontsize=9, loc="upper right")
    axes[1].set(title="Best lap so far vs CPU time", xlabel="CPU seconds",
                ylabel="best lap time (s)")
    axes[2].set(title="Success rate (seeds that completed a lap)",
                xlabel="attempts", ylabel="% of seeds", ylim=(-3, 103))
    for ax in axes:
        ax.grid(True, alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_png = os.path.join(RESULTS_DIR, "comparison.png")
    fig.savefig(out_png, dpi=110)
    print(f"Saved {out_png}")

    # -------- text summary table (also to results/summary.txt) --------
    lines = [
        f"Empirical comparison — {data['track']}  "
        f"({n_seeds} seeds/method, {budget} attempts/run)", "",
        f"{'method':<12}{'success':>9}{'med attempts':>14}{'med best lap':>14}{'med cpu':>10}",
        f"{'':<12}{'to lap':>9}{'to 1st lap':>14}{'(s)':>14}{'(s)':>10}",
        "-" * 59,
    ]
    for r in summary:
        first = str(r["first_lap"]) if r["first_lap"] is not None else "--"
        best = f"{r['best_lap']:.2f}" if r["best_lap"] is not None else "--"
        lines.append(
            f"{r['method']:<12}{r['success_%']:>7.0f}%"
            f"{first:>14}{best:>14}{r['cpu_s']:>10.1f}")
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(RESULTS_DIR, "summary.txt"), "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    main()
