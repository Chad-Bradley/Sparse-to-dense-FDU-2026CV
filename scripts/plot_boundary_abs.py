"""Absolute boundary/flat RMSE bar charts by method, in the single-factor layout.

Two figures:
    figures/boundary/method_boundary_rmse_bars.{png,pdf}
    figures/boundary/method_flat_rmse_bars.{png,pdf}

The y-axis is truncated (starts at 0.41 for boundary, 0.10 for flat) because
all methods are close; the axis start is written into the y-label.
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
DEFAULT_CSV = REPO_ROOT / "figures" / "tables" / "boundary_methods_abs.csv"

GROUP_COLORS = {
    "Post-process": SERIES[0],
    "Loss": SERIES[1],
    "Architecture (3ep)": SERIES[4],
    "Architecture (5ep)": SERIES[4],
}
GROUP_SHADE = {
    "Loss": "#e6f0fd",
    "Architecture (3ep)": "#e6f0fd",
    "Architecture (5ep)": "#fef1ea",
}


def load_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("boundary_rmse", "flat_rmse"):
            row[key] = float(row[key])
    return rows


def grouped(rows):
    out = []
    for row in rows:
        if not out or out[-1][0] != row["group"]:
            out.append((row["group"], []))
        out[-1][1].append(row)
    return out


def plot_metric(rows, metric, out_stem):
    groups = grouped(rows)
    positions, group_info = [], []
    x = 0.0
    for group, items in groups:
        start = x
        for _ in items:
            positions.append(x)
            x += 1.0
        group_info.append((start, x - 1.0, group))
        x += 0.0

    if metric == "boundary_rmse":
        bottom, top = 0.41, 0.46
        ylabel = "boundary RMSE (m)  -  axis starts at 0.41"
        title = "Boundary RMSE by method"
        offset = 0.0008
        label_y, line_y = 0.451, 0.449
        fig_w, fig_h = 24.0, 7.8
        value_fs, group_fs, xtick_fs = 13.0, 16.0, 14.0
        ylabel_fs, title_fs, ytick_fs = 15.0, 18.0, 13.0
    else:
        bottom, top = 0.10, 0.136
        ylabel = "flat RMSE (m)  -  axis starts at 0.10"
        title = "Flat RMSE by method"
        offset = 0.0004
        label_y, line_y = 0.1325, 0.131
        fig_w, fig_h = 22.0, 7.2
        value_fs, group_fs, xtick_fs = 11.5, 14.0, 12.5
        ylabel_fs, title_fs, ytick_fs = 13.5, 16.5, 11.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(bottom=0.31, top=0.88, left=0.055, right=0.99)

    for start, end, group in group_info:
        shade = GROUP_SHADE.get(group)
        if shade:
            ax.axvspan(start - 0.39, end + 0.39, color=shade, zorder=0)

    x = np.array(positions)
    values = np.array([row[metric] for row in rows])
    colors = ["#8a8a8a" if row["role"] == "baseline"
              else GROUP_COLORS[row["group"]] for row in rows]
    for xi, value, color, row in zip(x, values, colors, rows):
        note = row.get("note", "")
        ax.bar(xi, value - bottom, bottom=bottom, width=0.78, color=color,
               edgecolor=STATUS["critical"] if note else "white",
               linewidth=0.8 if note else 0.7,
               hatch="///" if note else None, zorder=2)
        ax.text(xi, value + offset, "{:.4f}".format(value),
                ha="center", va="bottom", fontsize=value_fs, color=INK, zorder=4)

    for start, end, group in group_info:
        ax.hlines(line_y, start + 0.05, end - 0.05,
                  color=GROUP_COLORS[group], linewidth=3.0, clip_on=False)
        ax.text((start + end) / 2.0, label_y, group, ha="center",
                va="bottom", fontsize=group_fs, color=INK, clip_on=False)

    ax.set_xticks(positions)
    ax.set_xticklabels([row["method"] for row in rows], rotation=30,
                       ha="right", fontsize=xtick_fs, rotation_mode="anchor")
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_ylim(bottom, top)
    ax.set_ylabel(ylabel, fontsize=ylabel_fs)
    ax.set_title(title, loc="left", fontsize=title_fs)
    style_axes(ax, grid_axis="y")
    ax.tick_params(axis="y", labelsize=ytick_fs)
    save(fig, out_stem)


def plot_combined(rows, out_stem):
    """Split bars: left half boundary RMSE, right half flat RMSE, no gap.

    The two metrics have very different scales, so they use left/right axes.
    """
    boundary_color = SERIES[0]
    flat_color = SERIES[1]
    baseline_color = "#8a8a8a"
    boundary_text = "#1b4f8a"
    flat_text = "#a84312"
    baseline_text = "#4d4d4d"

    groups = grouped(rows)
    positions, group_info = [], []
    x = 0.0
    for group, items in groups:
        start = x
        for _ in items:
            positions.append(x)
            x += 1.0
        group_info.append((start, x - 1.0, group))
        x += 0.0

    fig, ax = plt.subplots(figsize=(22.0, 7.2))
    fig.subplots_adjust(bottom=0.30, top=0.82, left=0.055, right=0.945)
    ax2 = ax.twinx()

    for start, end, group in group_info:
        shade = GROUP_SHADE.get(group)
        if shade:
            ax.axvspan(start - 0.39, end + 0.39, color=shade, zorder=0)

    x = np.array(positions)
    half = 0.39
    for xi, row in zip(x, rows):
        b = row["boundary_rmse"]
        f = row["flat_rmse"]
        note = row.get("note", "")
        if row["role"] == "baseline":
            bc = fc = baseline_color
            btext = ftext = baseline_text
        else:
            bc, fc = boundary_color, flat_color
            btext, ftext = boundary_text, flat_text
        edge = STATUS["critical"] if note else "white"
        ax.bar(xi - half / 2, b - 0.41, bottom=0.41, width=half,
               color=bc, edgecolor=edge, linewidth=0.8 if note else 0.7,
               hatch="///" if note else None, zorder=2)
        ax2.bar(xi + half / 2, f - 0.10, bottom=0.10, width=half,
                color=fc, edgecolor=edge, linewidth=0.8 if note else 0.7,
                hatch="///" if note else None, zorder=2)
        ax.text(xi - half / 2, b + 0.0008, "{:.4f}".format(b),
                ha="center", va="bottom", fontsize=8.5, color=btext, zorder=4)
        ax2.text(xi + half / 2, f + 0.0004, "{:.4f}".format(f),
                 ha="center", va="bottom", fontsize=8.5, color=ftext, zorder=4)

    ax.set_ylim(0.41, 0.46)
    ax2.set_ylim(0.10, 0.136)
    ax.set_ylabel("boundary RMSE (m)  -  axis starts at 0.41",
                  fontsize=13.5, color=boundary_text)
    ax2.set_ylabel("flat RMSE (m)  -  axis starts at 0.10",
                   fontsize=13.5, color=flat_text)
    ax.tick_params(axis="y", labelsize=11.5, colors=boundary_text)
    ax2.tick_params(axis="y", labelsize=11.5, colors=flat_text)
    ax.spines["left"].set_color(boundary_text)
    ax2.spines["right"].set_color(flat_text)
    ax2.spines["left"].set_visible(False)

    for start, end, group in group_info:
        ax.hlines(0.449, start + 0.05, end - 0.05,
                  color=GROUP_COLORS[group], linewidth=3.0, clip_on=False)
        ax.text((start + end) / 2.0, 0.451, group, ha="center",
                va="bottom", fontsize=14, color=INK, clip_on=False)

    ax.set_xticks(positions)
    ax.set_xticklabels([row["method"] for row in rows], rotation=30,
                       ha="right", fontsize=12.5, rotation_mode="anchor")
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_title("Boundary and flat RMSE by method",
                 loc="left", fontsize=16.5)
    style_axes(ax, grid_axis="y")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=boundary_color, label="boundary"),
        plt.Rectangle((0, 0), 1, 1, color=flat_color, label="flat"),
        plt.Rectangle((0, 0), 1, 1, color=baseline_color, label="baseline"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01),
              frameon=False, fontsize=14.5, handlelength=1.8,
              handleheight=1.3, labelspacing=0.45, borderaxespad=0.0)
    save(fig, out_stem)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    apply_style()
    rows = load_rows(Path(args.csv))
    out_dir = Path(args.out)
    plot_metric(rows, "boundary_rmse",
                out_dir / "boundary" / "method_boundary_rmse_bars")
    plot_metric(rows, "flat_rmse",
                out_dir / "boundary" / "method_flat_rmse_bars")
    plot_combined(rows, out_dir / "boundary" / "method_boundary_flat_bars")
    print("wrote", out_dir / "boundary" / "method_*_rmse_bars.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
