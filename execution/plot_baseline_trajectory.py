"""
plot_baseline_trajectory.py
============================
Draws the drone's flight trajectory as a solid red heatmap —
representing the baseline WITHOUT ML adaptive rollout
(full 100-step physics rollout at every single step).

Reads trajectory positions from .tmp/ml_stats.csv

Usage:
    python execution/plot_baseline_trajectory.py
    python execution/plot_baseline_trajectory.py --save
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

STATS_PATH = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'ml_stats.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'plots')

ROLLOUT_HORIZON = 100
OBS1 = (-3.0, 0.0)
OBS2 = (-5.0, 0.0)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 120,
})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Save PNG to .tmp/plots/")
    parser.add_argument("--input", default=STATS_PATH)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"File not found: {args.input}")
        print("Run first:  python execution/collect_ml_stats.py")
        sys.exit(1)

    df = pd.read_csv(args.input)
    x = df["pos_x"].values
    y = df["pos_y"].values

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle(
        "Digital Twin — Baseline (No ML)\nTrajectory: Full Physics Rollout at Every Step",
        fontsize=13, fontweight="bold"
    )

    ax.scatter(x, y, c="#e74c3c", s=6, alpha=0.8, zorder=2,
               label=f"Full rollout ({ROLLOUT_HORIZON} steps, every frame)")

    # Start / end markers
    ax.plot(x[0],  y[0],  "o", color="#2ecc71", markersize=10, zorder=6, label="Start")
    ax.plot(x[-1], y[-1], "s", color="#2c3e50", markersize=10, zorder=6, label="End")

    # Obstacle circles
    for ox, oy in [OBS1, OBS2]:
        circle = plt.Circle((ox, oy), 0.14, color="#e67e22",
                             zorder=5, linewidth=1.5, fill=True, alpha=0.8)
        ax.add_patch(circle)
        ax.text(ox + 0.18, oy + 0.23, f"obstacle", fontsize=8,
                color="#e67e22", va="center")

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_aspect("equal")
    ax.invert_xaxis()
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()

    if args.save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out = os.path.join(OUTPUT_DIR, "plot_baseline_trajectory.png")
        plt.savefig(out, bbox_inches="tight", dpi=150)
        print(f"Saved -> {out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
