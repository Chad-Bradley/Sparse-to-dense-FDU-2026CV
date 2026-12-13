"""V8: boundary-method dumbbell plot.

Input is the tidy table ``figures/tables/boundary_methods.csv`` (values copied
from BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md).  All deltas are relative to
the "control" row.

    python -m scripts.plot_boundary_methods
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._plot_style import (DEFAULT_OUT, INK, INK_2, NEUTRAL, SERIES,
                                 apply_style, save, style_axes)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "figures" / "tables" / "boundary_methods.csv"


def load(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("image_rmse", "boundary_rmse", "flat_rmse"):
            row[key] = float(row[key])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="V8 boundary method plot")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    apply_style()
    rows = load(Path(args.csv))
    control = next(row for row in rows if row["method"].startswith("control"))
    methods = [row for row in rows if not row["method"].startswith("control")]
    methods.sort(key=lambda row: (
        row["boundary_rmse"] - control["boundary_rmse"]) / control["boundary_rmse"])

    metrics = [
        ("boundary_rmse", "boundary RMSE", SERIES[0]),
        ("flat_rmse", "flat RMSE", SERIES[1]),
        ("image_rmse", "image RMSE", SERIES[2]),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    yticks, ylabels = [], []
    for i, row in enumerate(methods):
        deltas = [((row[key] - control[key]) / control[key]) * 100.0
                  for key, _, _ in metrics]
        ax.hlines(i, min(deltas), max(deltas), color="#d9d9d9", linewidth=3,
                  zorder=1)
        for (key, _, color), delta in zip(metrics, deltas):
            ax.plot(delta, i, "o", color=color, markersize=7, zorder=3)
        # label the two boundary-relevant metrics; image cost stays in the table
        ax.annotate("{:+.1f}%".format(deltas[0]), xy=(deltas[0], i),
                    xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color=SERIES[0])
        ax.annotate("{:+.1f}%".format(deltas[1]), xy=(deltas[1], i),
                    xytext=(0, -11), textcoords="offset points",
                    ha="center", fontsize=7.5, color=SERIES[1])
        yticks.append(i)
        ylabels.append(row["method"])

    ax.axvline(0, color=NEUTRAL, linewidth=1.0)
    ax.axvline(-5, color=SERIES[0], linestyle="--", linewidth=1.0, alpha=0.6)
    ax.text(-5, -0.55, "5% target", ha="center", va="bottom",
            fontsize=7.5, color=SERIES[0])
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.invert_yaxis()
    ax.set_ylim(len(methods) - 0.4, -0.95)
    ax.set_xlim(-3.2, 8.6)
    ax.set_xlabel("Delta vs control (%)  -  boundary / flat lower is better")
    ax.set_title("Boundary methods: all changes stay far below the 5% target",
                 loc="left")
    style_axes(ax, grid_axis="x")
    handles = [plt.Line2D([], [], color=color, marker="o", linestyle="none",
                          label=label) for _, label, color in metrics]
    ax.legend(handles=handles, loc="lower right")

    fig.tight_layout()
    save(fig, Path(args.out) / "boundary" / "method_dumbbell")

    # tidy delta table
    out_csv = Path(args.out) / "tables" / "boundary_methods_delta.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "boundary_delta_pct", "flat_delta_pct", "image_delta_pct"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in methods:
            writer.writerow({
                "method": row["method"],
                "boundary_delta_pct": round(
                    (row["boundary_rmse"] - control["boundary_rmse"])
                    / control["boundary_rmse"] * 100.0, 2),
                "flat_delta_pct": round(
                    (row["flat_rmse"] - control["flat_rmse"])
                    / control["flat_rmse"] * 100.0, 2),
                "image_delta_pct": round(
                    (row["image_rmse"] - control["image_rmse"])
                    / control["image_rmse"] * 100.0, 2),
            })
    print("V8 dumbbell -> {}".format(Path(args.out) / "boundary"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
