"""Build the two figures missing from the report set, for the 5-min PPT.

    figures/ppt/baseline_vs_final.png   P4: 3 bars, mean +- std
    figures/ppt/architecture.png        P3: baseline + A/B/C + lr diagram
    figures/ppt/task_panel.png          P2: RGB | SPARSE | GT | PRED
    figures/ppt/qualitative_342.png     P8: crop of compare_342 (3x3 preds)

Run from the repo root:
    python -m scripts.make_ppt_figures
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from scripts._plot_style import (INK, INK_2, NEUTRAL, SERIES, STATUS,
                                 SURFACE, apply_style, save, style_axes)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "figures" / "ppt"


def _read_master():
    path = REPO_ROOT / "runs" / "results" / "_summary" / "master_canonical_runs.csv"
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _agg(rows, group):
    vals = [float(row["rmse"]) for row in rows if row["group"] == group]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), len(vals)


def _metric(rows, group, key):
    vals = [float(row[key]) for row in rows if row["group"] == group]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def make_bar_chart():
    rows = _read_master()
    specs = [
        ("ab_base", "baseline\nlr=0.01", "#9dc8f7"),
        ("ab_base_lr02", "baseline\nlr=0.02", "#519ced"),
        ("ab_sens_lr02", "MaskSkip-S2D\nlr=0.02", "#0e3d7e"),
    ]
    metrics = [
        ("rmse", "image RMSE (m)  -  lower is better",
         (0.0, 0.21), 0.0, 0.008),
        ("absrel", "AbsRel  -  lower is better",
         (0.0, 0.05), 0.0, 0.002),
        ("delta1", "δ1  -  higher is better",
         (0.97, 1.0), 0.97, 0.0008),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    x = np.arange(len(specs))
    colors = [spec[2] for spec in specs]
    labels = [spec[1] for spec in specs]

    for ax, (key, ylabel, ylim, bottom, offset) in zip(axes, metrics):
        means, errs = [], []
        for group, _, _ in specs:
            mean, std = _metric(rows, group, key)
            means.append(mean)
            errs.append(std)
        means = np.array(means)
        errs = np.array(errs)
        ax.bar(x, means - bottom, bottom=bottom, width=0.56,
               color=colors, edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(x, means, yerr=errs, fmt="none", ecolor=INK,
                    elinewidth=1.3, capsize=3, zorder=3)
        for xi, value, err in zip(x, means, errs):
            ax.text(xi, value + err + offset, "{:.4f}".format(value),
                    ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
        style_axes(ax)

    axes[2].set_yticks([0.97, 0.98, 0.99, 1.0])
    axes[2].set_yticklabels(["0.97", "0.98", "0.99", "1.00"])

    fig.tight_layout()
    save(fig, OUT / "baseline_vs_final")


def _box(ax, xy, w, h, text, edge, face="#f7f7f4", fontsize=9,
         linestyle="-"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.3, edgecolor=edge, facecolor=face, linestyle=linestyle,
        zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=INK, zorder=3)


def _arrow(ax, start, end, color=NEUTRAL, rad=0.0, style="-|>", lw=1.4,
           linestyle="-"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=11,
        linewidth=lw, color=color, linestyle=linestyle,
        connectionstyle="arc3,rad={}".format(rad), zorder=1))


def make_architecture():
    fig, ax = plt.subplots(figsize=(13.0, 5.4))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    y = 3.05
    h = 1.0
    boxes = [
        (0.25, "RGB + sparse\n4×228×304", NEUTRAL),
        (2.35, "ResNet50 encoder\n2048×8×10", SERIES[0]),
        (4.55, "conv2 1×1 + BN\n1024×8×10", NEUTRAL),
        (6.75, "UpProj ×4\n64×128×160", SERIES[1]),
        (8.95, "conv3 + bilinear\n1×228×304", NEUTRAL),
        (11.15, "Dense depth\n228×304", NEUTRAL),
    ]
    width = 1.75
    for x, text, edge in boxes:
        _box(ax, (x, y), width, h, text, edge)
    for i in range(len(boxes) - 1):
        _arrow(ax, (boxes[i][0] + width, y + h / 2),
               (boxes[i + 1][0], y + h / 2))

    # C: U-Net skips, four curved arrows from encoder bottom to decoder bottom
    enc_x = 2.35 + width / 2
    dec_x = 6.75 + width / 2
    for i, offset in enumerate(np.linspace(-0.22, 0.22, 4)):
        _arrow(ax, (enc_x + offset * 2.2, y),
               (dec_x + offset * 2.2, y), color=SERIES[2],
               rad=0.35, lw=1.3)
    ax.text((enc_x + dec_x) / 2, 1.55,
            "C: U-Net skips ×4\n(encoder → UpProj decoder)",
            ha="center", va="center", fontsize=9.5, color=SERIES[2])

    # B: invalid-point adapter at the input
    _box(ax, (0.25, 1.15), 2.2, 0.9,
         "B: invalid_mode=sparse\ninvalid-depth adapter", SERIES[1],
         fontsize=8.5)
    _arrow(ax, (1.35, 2.05), (1.35, 3.02), color=SERIES[1])

    # A: training-only augmentation switch
    _box(ax, (0.10, 4.45), 3.4, 0.65,
         "A: no geometric / color augmentation\n(training only)",
         STATUS["critical"], fontsize=8.5, linestyle="--")
    ax.plot([0.25, 2.05], [4.42, 4.42], linestyle="--",
            color=STATUS["critical"], linewidth=1.0)

    # lr badge
    _box(ax, (6.75, 4.40), 2.5, 0.62, "lr: 0.01 → 0.02", INK,
         face="#eef3fb", fontsize=9.5)

    # footer
    ax.text(0.25, 0.35,
            "Fixed: MSE · batch 8 · 15 epochs · 500 uniform points · "
            "ImageNet-pretrained ResNet50 · NYU Depth V2",
            fontsize=9, color=INK_2)
    ax.text(0.25, 5.38, "Baseline path + our three switches",
            fontsize=13, color=INK)
    fig.tight_layout()
    save(fig, OUT / "architecture")


def make_copies():
    task_src = (REPO_ROOT / "runs" / "results" / "ab_sens_lr02_sd1"
                / "eval" / "val" / "best.pth_refined" / "sample_000.png")
    if task_src.is_file():
        shutil.copyfile(task_src, OUT / "task_panel.png")

    grid = REPO_ROOT / "figures" / "qualitative" / "compare_342.png"
    if grid.is_file():
        im = Image.open(grid)
        w, h = im.size
        # left 3x3 block: context row + two prediction rows; crop out the
        # metrics table and |err| block on the right
        box = (int(0.015 * w), int(0.09 * h),
               int(0.472 * w), int(0.815 * h))
        im.crop(box).save(OUT / "qualitative_342.png")


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    make_bar_chart()
    make_architecture()
    make_copies()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
