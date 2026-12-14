"""Boundary-method delta bar chart, in the single-factor ablation layout.

Input: figures/tables/boundary_methods_plot.csv
Output: figures/boundary/method_delta_bars.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._plot_style import (DEFAULT_OUT, INK, INK_2, SERIES, STATUS,
                                 apply_style, save, style_axes)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "figures" / "tables" / "boundary_methods_plot.csv"


def load_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("boundary_delta", "flat_delta", "boundary_rmse",
                    "flat_rmse", "baseline_boundary", "baseline_flat"):
            row[key] = float(row[key])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    apply_style()
    plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    rows = load_rows(Path(args.csv))
    bars = [row for row in rows if row.get("note") != "未收敛"]
    omitted = [row for row in rows if row.get("note") == "未收敛"]

    groups = []
    for row in bars:
        if not groups or groups[-1][0] != row["group"]:
            groups.append((row["group"], []))
        groups[-1][1].append(row)

    positions, group_info = [], []
    x = 0.0
    for group, items in groups:
        start = x
        for _ in items:
            positions.append(x)
            x += 1.0
        group_info.append((start, x - 1.0, group))
        x += 0.7

    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    fig.subplots_adjust(bottom=0.29, top=0.88, left=0.07, right=0.99)

    b_vals = [row["boundary_delta"] for row in bars]
    f_vals = [row["flat_delta"] for row in bars]
    x = np.array(positions)
    ax.bar(x - 0.18, b_vals, width=0.34, color=SERIES[0],
           edgecolor="white", linewidth=0.7, label="边界 Δ", zorder=2)
    ax.bar(x + 0.18, f_vals, width=0.34, color=SERIES[1],
           edgecolor="white", linewidth=0.7, label="平坦 Δ", zorder=2)

    for xi, b, f in zip(x, b_vals, f_vals):
        for value, xx in ((b, xi - 0.18), (f, xi + 0.18)):
            ax.text(xx, value + (0.18 if value >= 0 else -0.18),
                    "{:+.1f}%".format(value), ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=8.5, color=INK, zorder=4)

    ax.axhline(0, color=INK, linewidth=1.2, zorder=1)
    ax.axhline(-5, color=STATUS["critical"], linestyle="--",
               linewidth=1.2, alpha=0.8, zorder=1)
    ax.text(-0.55, -4.7, "5% 目标", fontsize=8.5,
            color=STATUS["critical"], va="bottom")

    for start, end, group in group_info:
        ax.hlines(7.9, start + 0.05, end - 0.05, color="#d9d9d9",
                  linewidth=3.0, clip_on=False)
        ax.text((start + end) / 2.0, 8.05, group, ha="center",
                va="bottom", fontsize=10.5, color=INK, clip_on=False)

    ax.set_xticks(positions)
    ax.set_xticklabels([row["method"] for row in bars], rotation=30,
                       ha="right", fontsize=9.5, rotation_mode="anchor")
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_ylim(-6, 8.8)
    ax.set_yticks([-6, -4, -2, 0, 2, 4, 6, 8])
    ax.set_ylabel("相对对照的变化（%）", fontsize=10.5)
    ax.set_title("边界方法相对对照的变化（负值更好）", loc="left", fontsize=13)
    ax.legend(loc="upper right", frameon=False)
    style_axes(ax, grid_axis="y")

    note = ("0 = 各自对照：引导滤波对照最终模型；边界加权/梯度/BerHu/"
            "top-5%/边缘残差头对照 3ep control；CSPN-lite 对照 5ep control。")
    if omitted:
        parts = []
        for row in omitted:
            parts.append("{} 未收敛，未画入（boundary {:+.1f}%，flat {:+.0f}%）".format(
                row["method"], row["boundary_delta"], row["flat_delta"]))
        note += "\n" + "；".join(parts) + "。"
    fig.text(0.01, 0.012, note, fontsize=8, color=INK_2)

    out_dir = Path(args.out)
    save(fig, out_dir / "boundary" / "method_delta_bars")
    print("wrote", out_dir / "boundary" / "method_delta_bars.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
