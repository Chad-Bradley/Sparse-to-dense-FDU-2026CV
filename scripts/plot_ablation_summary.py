"""Batch-1 ablation figures (V1-V6), no checkpoint required.

Reads the canonical run table plus each run's config/metrics, then draws:

    forest_single_factor      categorical bar chart, one color per ablation group
    interaction_2x2x2         A (aug off) x B (sparse) x C (U-Net skips)
    seed_spread               per-seed RMSE, unstable configs highlighted
    validation_curves         2x2 aggregation: structure / lr / epochs / final
    all_ablations             all 2x2x2 cells + lr/batch/epoch sensitivity
    sensitivity               lr / batch size / epochs, three panels

Usage (from the repo root):

    python -m scripts.plot_ablation_summary
    python -m scripts.plot_ablation_summary --only v1 v3
    python -m scripts.plot_ablation_summary --root runs/results --out figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._plot_style import (DEFAULT_OUT, GRID, INK, INK_2, NEUTRAL,
                                 SERIES, STATUS, apply_style, save,
                                 style_axes)

# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

MASTER_REL = Path("_summary") / "master_canonical_runs.csv"


@dataclass
class RunRow:
    run: str
    group: str
    seed: int
    rmse: float
    absrel: float
    config: dict


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _read_metrics(path: Path):
    rows = []
    if not path.is_file():
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            row = {}
            for key, value in rec.items():
                if key == "stage":
                    row[key] = value
                else:
                    try:
                        row[key] = float(value)
                    except (TypeError, ValueError):
                        row[key] = float("nan")
            rows.append(row)
    return rows


def load_rows(root: Path, master: Path | None = None) -> list:
    master = master or (root / MASTER_REL)
    rows = []
    if master.is_file():
        with open(master, newline="", encoding="utf-8-sig") as f:
            for rec in csv.DictReader(f):
                run = rec["run"]
                cfg = _read_json(root / run / "config.json")
                rows.append(RunRow(
                    run=run,
                    group=rec["group"],
                    seed=int(float(rec["seed"])),
                    rmse=float(rec["rmse"]),
                    absrel=float(rec.get("absrel") or "nan"),
                    config=cfg,
                ))
        return rows

    # fallback: scan completed runs (keeps every duplicate seed; prefer the
    # canonical CSV whenever it exists).
    from s2d.reporting import base_config_of, best_row, iter_completed_runs
    for run in iter_completed_runs(root):
        best = best_row(run)
        if best is None:
            continue
        rows.append(RunRow(
            run=run.name,
            group=base_config_of(run.name),
            seed=int(run.config.get("seed", 0)),
            rmse=float(best["val_rmse"]),
            absrel=float(best.get("val_absrel", "nan")),
            config=run.config,
        ))
    return rows


def aggregate(rows: list) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    stats = {}
    for group, items in groups.items():
        vals = [item.rmse for item in items]
        stats[group] = {
            "n": len(vals),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "vals": vals,
            "runs": [item.run for item in items],
            "seeds": [item.seed for item in items],
        }
    return stats


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------

PRETTY = {
    # loss
    "ab_loss_berhu": "BerHu",
    "ab_loss_l1": "L1",
    "ab_loss_scale_inv": "scale-invariant",
    "ab_loss_log": "log",
    # augmentation
    "ab_aug_none": "no augmentation (A)",
    "ab_aug_no_geometry": "no geometry",
    "ab_aug_no_color": "no ColorJitter",
    "ab_aug_lighting": "lighting 0.1",
    "ab_aug_translate20": "translate +-20",
    "ab_aug_depth_noise": "depth noise",
    "ab_aug_no_norm": "no ImageNet norm",
    "ab_aug_spars_dynamic": "dynamic uniform",
    # upsampling
    "ab_up_upconv": "upconv",
    "ab_up_deconv2": "deconv2",
    "ab_up_deconv3": "deconv3",
    "ab_up_learned": "learned upsample",
    # invalid points
    "ab_inv_sentinel": "sentinel",
    "ab_inv_mask": "mask",
    "ab_inv_sparse": "sparse (unstable)",
    # network
    "ab_struct_skip": "U-Net skips",
    "ab_struct_ms": "multiscale",
    "ab_struct_ms_skip": "multiscale + skips",
    "ab_struct_cont": "continued control",
    "ab_struct_refiner": "CSPN-lite refiner",
    # final combos
    "ab_final_none_sparse": "A+B",
    "ab_final_none_skip": "A+C",
    "ab_final_aug_sparse_skip": "B+C",
    "ab_final_none_sparse_skip": "A+B+C",
    "ab_final_none_sentinel_skip": "A+B'+C (sentinel)",
    "ab_final_none_msskip_sparse": "multiscale + skips + sparse",
    "ab_base": "baseline",
    "ab_base_lr02": "baseline (lr=0.02)",
    "ab_sens_lr02": "A+B+C (lr=0.02)",
}

UNSTABLE = {"ab_inv_sparse", "ab_final_none_sparse",
            "ab_final_none_msskip_sparse"}

SECTIONS_SINGLE = [
    ("Loss", [("ab_loss_berhu", "berhu"), ("ab_loss_l1", "l1"),
              ("ab_loss_scale_inv", "scale-invariant"), ("ab_loss_log", "log")]),
    ("Augmentation", [("ab_aug_none", "no augmentation"),
                      ("ab_aug_no_geometry", "no geometry"),
                      ("ab_aug_no_color", "no ColorJitter"),
                      ("ab_aug_lighting", "lighting 0.1"),
                      ("ab_aug_translate20", "translate +-20"),
                      ("ab_aug_depth_noise", "depth noise"),
                      ("ab_aug_no_norm", "no ImageNet norm"),
                      ("ab_aug_spars_dynamic", "dynamic uniform")]),
    ("Upsampling", [("ab_up_upconv", "upconv"), ("ab_up_deconv2", "deconv2"),
                    ("ab_up_deconv3", "deconv3"),
                    ("ab_up_learned", "learned upsample")]),
    ("Invalid points", [("ab_inv_sentinel", "sentinel"), ("ab_inv_mask", "mask"),
                        ("ab_inv_sparse", "sparse (unstable)")]),
    ("Network", [("ab_struct_skip", "U-Net skips"),
                 ("ab_struct_ms", "multiscale"),
                 ("ab_struct_ms_skip", "multiscale + skips"),
                 ("ab_struct_cont", "continued control (5 ep)"),
                 ("ab_struct_refiner", "CSPN-lite refiner (8 ep)")]),
]

# ---------------------------------------------------------------------------
# V1: single-factor strip plot, x = ablation group
# ---------------------------------------------------------------------------

def plot_forest(repo_root: Path, stats: dict, out_dir: Path) -> None:
    """Categorical bar chart: absolute val RMSE, one color per ablation group.

    The final-combination summary figure was removed; V2 (the 2x2x2 matrix)
    covers that story.  There is no delta and no multi-seed marker legend.
    """
    baseline = stats["ab_base"]["mean"]

    positions = [0.0]
    labels = ["baseline"]
    values = [baseline]
    colors = [INK_2]

    group_info = []
    x = 1.2  # leave a gap after baseline
    for si, (section, items) in enumerate(SECTIONS_SINGLE):
        color = SERIES[si % len(SERIES)]
        points = []
        for group, label in items:
            if group in stats:
                points.append((stats[group]["mean"], label, group))
        if not points:
            continue
        # best (lowest RMSE) first inside each group
        points.sort(key=lambda item: item[0])
        start = x
        for value, label, group in points:
            positions.append(x)
            labels.append(label)
            values.append(value)
            colors.append(color)
            x += 1.0
        group_info.append((start, x - 1.0, section, color))
        x += 0.65  # gap between groups

    fig, ax = plt.subplots(figsize=(14.5, 6.0))
    fig.subplots_adjust(bottom=0.26, top=0.88, left=0.060, right=0.99)

    ax.bar(positions, values, width=0.78, color=colors, edgecolor="white",
           linewidth=0.7, zorder=2)
    for pos, value in zip(positions, values):
        ax.text(pos, value + 0.006, "{:.3f}".format(value), ha="center",
                va="bottom", fontsize=7.8, color=INK, zorder=4)

    # baseline reference line and separator
    ax.axhline(baseline, color=INK_2, linestyle="--", linewidth=1.0,
               alpha=0.45, zorder=1)
    ax.axvline(0.6, color=GRID, linewidth=1.0, zorder=0)

    # category labels above each bar cluster, with a colored underline
    for start, end, section, color in group_info:
        ax.hlines(0.415, start + 0.05, end - 0.05, color=color,
                  linewidth=3.0, clip_on=False)
        ax.text((start + end) / 2.0, 0.422, section, ha="center",
                va="bottom", fontsize=10.5, color=INK, clip_on=False)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.8,
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_ylim(0, 0.44)
    ax.set_ylabel("val RMSE (m)", fontsize=10.5)
    ax.set_title("Single-factor ablations (absolute val RMSE, lr=0.01, "
                 "15 epochs, 500 points)", loc="left", fontsize=13)
    style_axes(ax, grid_axis="y")

    save(fig, out_dir / "ablation" / "forest_single_factor")


# ---------------------------------------------------------------------------
# V2: 2x2x2 interaction
# ---------------------------------------------------------------------------

# (aug_off A, sparse B, skips C) -> canonical group
CELLS = {
    (0, 0, 0): "ab_base",
    (1, 0, 0): "ab_aug_none",
    (0, 1, 0): "ab_inv_sparse",
    (1, 1, 0): "ab_final_none_sparse",
    (0, 0, 1): "ab_struct_skip",
    (1, 0, 1): "ab_final_none_skip",
    (0, 1, 1): "ab_final_aug_sparse_skip",
    (1, 1, 1): "ab_final_none_sparse_skip",
}


def plot_interaction(stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, c in zip(axes, (0, 1)):
        ends = []
        for b, color, label in ((0, SERIES[0], "zero (baseline)"),
                                (1, SERIES[1], "sparse (B)")):
            xs, ys, es = [], [], []
            for x, a in enumerate((0, 1)):
                stat = stats[CELLS[(a, b, c)]]
                xs.append(x)
                ys.append(stat["mean"])
                es.append(stat["std"])
            ax.errorbar(xs, ys, yerr=es, fmt="-o", color=color,
                        ecolor=color, elinewidth=1.2, capsize=3,
                        markersize=6, label=label)
            ends.append((ys[-1], color))
        # de-overlap the two end labels (they collide in the C=1 panel)
        ends.sort()
        gap = 0.03
        if len(ends) == 2 and ends[1][0] - ends[0][0] < gap:
            mid = (ends[0][0] + ends[1][0]) / 2.0
            placed = [mid - gap / 2.0, mid + gap / 2.0]
        else:
            placed = [value for value, _ in ends]
        for (value, color), ty in zip(ends, placed):
            moved = abs(ty - value) > 1e-9
            ax.annotate("{:.4f}".format(value), xy=(1, value),
                        xytext=(1.03, ty), textcoords="data",
                        color=color, fontsize=8, va="center", ha="left",
                        arrowprops=dict(arrowstyle="-", color=color,
                                        linewidth=0.6, alpha=0.6)
                        if moved else None)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["aug on (A=0)", "aug off (A=1)"])
        ax.set_xlim(-0.25, 1.25)
        ax.set_xlabel("A: augmentation")
        ax.set_title("C: no U-Net skips" if c == 0 else "C: U-Net skips",
                     loc="left")
        style_axes(ax)
    axes[0].set_ylabel("val RMSE (lower is better)")
    axes[0].legend(loc="upper left")
    fig.suptitle("2x2x2 combination matrix (mean +- std over seeds)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir / "final_combo" / "interaction_2x2x2")

    # tidy table for the report / later scripts
    rows = []
    for (a, b, c), group in CELLS.items():
        stat = stats[group]
        rows.append({
            "A_aug_off": a, "B_sparse": b, "C_skips": c,
            "group": group, "n": stat["n"],
            "rmse_mean": stat["mean"], "rmse_std": stat["std"],
            "seeds": " ".join(str(s) for s in stat["seeds"]),
            "runs": " ".join(stat["runs"]),
        })
    _write_csv(out_dir / "tables" / "final_combo_2x2x2.csv",
               ["A_aug_off", "B_sparse", "C_skips", "group", "n",
                "rmse_mean", "rmse_std", "seeds", "runs"], rows)


# ---------------------------------------------------------------------------
# V3: seed spread
# ---------------------------------------------------------------------------

SEED_CONFIGS = [
    ("ab_base", "baseline"),
    ("ab_aug_none", "no_aug"),
    ("ab_inv_sparse", "sparse"),
    ("ab_struct_skip", "U-Net"),
    ("ab_final_none_sparse", "no_aug+sparse"),
    ("ab_final_none_skip", "no_aug+U-Net"),
    ("ab_final_aug_sparse_skip", "sparse+U-Net"),
    ("ab_final_none_sparse_skip", "no_aug+sparse+U-Net"),
]


def plot_seed_spread(stats: dict, rows: list, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    by_run = {row.run: row for row in rows}
    yticks, ylabels = [], []
    for i, (group, label) in enumerate(SEED_CONFIGS):
        stat = stats[group]
        unstable = group in UNSTABLE
        color = STATUS["critical"] if unstable else SERIES[0]
        marker = "X" if unstable else "o"
        items = [by_run[r] for r in stat["runs"]]
        vals = [item.rmse for item in items]
        ax.hlines(i, min(vals), max(vals), color="#d9d9d9", linewidth=3,
                  zorder=1)
        for item in items:
            jitter = (item.seed - 1) * 0.10
            ax.plot(item.rmse, i + jitter, marker=marker, color=color,
                    markersize=7 if unstable else 5, linestyle="none",
                    zorder=3)
        ax.plot(stat["mean"], i, marker="|", color=INK, markersize=14,
                linestyle="none", zorder=4)
        if unstable:
            worst = max(items, key=lambda item: item.rmse)
            ax.annotate("{:.3f}".format(worst.rmse),
                        xy=(worst.rmse, i + (worst.seed - 1) * 0.10),
                        xytext=(5, 5), textcoords="offset points",
                        fontsize=7, color=STATUS["critical"])
        yticks.append(i)
        ylabels.append(label + ("  (unstable)" if unstable else ""))
    ax.set_yticks(yticks)
    ax.set_yticklabels([])          # custom left-aligned labels below
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.11, 0.72)
    ax.set_xticks([0.15, 0.2, 0.3, 0.5, 0.7])
    ax.set_xticklabels(["0.15", "0.2", "0.3", "0.5", "0.7"])
    ax.minorticks_off()
    ax.set_xlabel("val RMSE per seed (log scale, lower is better)")
    ax.set_title("Seed spread of the ablation cells", loc="left")
    style_axes(ax, grid_axis="x")
    handles = [
        plt.Line2D([], [], color=SERIES[0], marker="o", linestyle="none",
                   label="stable"),
        plt.Line2D([], [], color=STATUS["critical"], marker="X",
                   linestyle="none", label="unstable (sparse, no_aug+sparse)"),
        plt.Line2D([], [], color=INK, marker="|", linestyle="none",
                   markersize=12, label="mean"),
    ]
    ax.legend(handles=handles, loc="lower right")

    # keep a wide left margin and draw the row labels left-aligned at one
    # common x coordinate (instead of matplotlib's default right alignment)
    fig.subplots_adjust(left=0.26, right=0.98, top=0.90, bottom=0.14)
    fig.canvas.draw()
    for tick, label in zip(yticks, ylabels):
        y_disp = ax.transData.transform((0, tick))[1]
        y_fig = fig.transFigure.inverted().transform((0, y_disp))[1]
        fig.text(0.06, y_fig, label, ha="left", va="center",
                 fontsize=8.8, color=INK_2)
    save(fig, out_dir / "ablation" / "seed_spread")

    table = []
    for group, label in SEED_CONFIGS:
        for row in sorted((r for r in rows if r.group == group),
                          key=lambda r: r.seed):
            table.append({"config": label, "run": row.run, "seed": row.seed,
                          "val_rmse": row.rmse, "val_absrel": row.absrel})
    _write_csv(out_dir / "tables" / "seed_spread.csv",
               ["config", "run", "seed", "val_rmse", "val_absrel"], table)


# ---------------------------------------------------------------------------
# V4: aggregated validation curves
# ---------------------------------------------------------------------------

CURVE_PANELS = [
    ("Structure (lr=0.01)", [
        ("baseline", "ab_base"),
        ("A+C", "ab_final_none_skip"),
        ("A+B+C", "ab_final_none_sparse_skip"),
    ]),
    ("Learning rate (A+B+C)", [
        ("lr=0.005", "ab_sens_lr005"),
        ("lr=0.01", "ab_final_none_sparse_skip"),
        ("lr=0.02", "ab_sens_lr02"),
    ]),
    ("Epoch budget (A+B+C, lr=0.01)", [
        ("15 epochs", "ab_final_none_sparse_skip"),
        ("20 epochs", "ab_sens_epochs20"),
    ]),
    ("Final protocol", [
        ("baseline lr=0.02", "ab_base_lr02"),
        ("A+B+C lr=0.02", "ab_sens_lr02"),
    ]),
]


def _metric_series(root: Path, group: str, rows: list):
    """epoch -> (mean, std, n) of val_rmse across the group's seeds."""
    by_epoch = defaultdict(list)
    for row in rows:
        if row.group != group:
            continue
        for rec in _read_metrics(root / row.run / "metrics.csv"):
            epoch = rec.get("epoch")
            value = rec.get("val_rmse")
            if epoch is None or not math.isfinite(value):
                continue
            by_epoch[int(epoch)].append(value)
    epochs = sorted(by_epoch)
    means = np.array([np.mean(by_epoch[e]) for e in epochs])
    stds = np.array([np.std(by_epoch[e], ddof=1) if len(by_epoch[e]) > 1 else 0.0
                     for e in epochs])
    return epochs, means, stds


def plot_curves(root: Path, rows: list, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    for ax, (title, configs) in zip(axes.ravel(), CURVE_PANELS):
        ends = []
        for color, (label, group) in zip(SERIES, configs):
            epochs, means, stds = _metric_series(root, group, rows)
            if not epochs:
                continue
            ax.plot(epochs, means, color=color, linewidth=2.0)
            if np.any(stds > 0):
                ax.fill_between(epochs, means - stds, means + stds,
                                color=color, alpha=0.15, linewidth=0)
            ends.append((float(means[-1]), label, color))
            end_epoch = epochs[-1]
        for epoch in (5, 10):
            ax.axvline(epoch, color="#d9d9d9", linewidth=1.0,
                       linestyle="--", zorder=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val RMSE")
        style_axes(ax)
        # direct end labels, de-overlapped
        ends.sort()
        if ends:
            lo, hi = ax.get_ylim()
            gap = (hi - lo) * 0.07
            used = []
            for value, label, color in ends:
                ty = value
                for previous in used:
                    if abs(ty - previous) < gap:
                        ty = previous + gap
                used.append(ty)
                ax.annotate(label, xy=(max(ax.get_xlim()[0], end_epoch),
                                       value),
                            xytext=(max(ax.get_xlim()[1], end_epoch) + 0.5,
                                    ty),
                            textcoords="data", color=color, fontsize=7.5,
                            va="center", ha="left",
                            arrowprops=dict(arrowstyle="-", color=color,
                                            linewidth=0.6, alpha=0.6))
        ax.legend([plt.Line2D([], [], color=c) for _, _, c in ends],
                  [label for _, label, _ in ends], loc="upper right")
    fig.suptitle("Validation curves, mean +- std across seeds",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir / "curves" / "validation_curves")

    table = []
    for title, configs in CURVE_PANELS:
        for label, group in configs:
            epochs, means, stds = _metric_series(root, group, rows)
            if not epochs:
                continue
            table.append({"panel": title, "config": label, "group": group,
                          "final_epoch": epochs[-1],
                          "final_val_rmse": float(means[-1]),
                          "final_std": float(stds[-1]),
                          "best_val_rmse": float(np.min(means)),
                          "best_epoch": int(epochs[int(np.argmin(means))])})
    _write_csv(out_dir / "tables" / "curve_summary.csv",
               ["panel", "config", "group", "final_epoch", "final_val_rmse",
                "final_std", "best_val_rmse", "best_epoch"], table)


# ---------------------------------------------------------------------------
# utils / main
# ---------------------------------------------------------------------------

def _write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_sensitivity(stats: dict, out_dir: Path) -> None:
    """One large bar chart: baseline + learning-rate / epoch sensitivity."""
    groups = [
        ("Baseline", "#666666", [
            ("baseline lr=0.01", "ab_base"),
            ("baseline lr=0.02", "ab_base_lr02"),
        ]),
        ("Learning rate", SERIES[0], [
            ("lr=0.005", "ab_sens_lr005"),
            ("lr=0.01", "ab_final_none_sparse_skip"),
            ("lr=0.02", "ab_sens_lr02"),
        ]),
        ("Epochs", SERIES[2], [
            ("15 ep", "ab_final_none_sparse_skip"),
            ("20 ep", "ab_sens_epochs20"),
        ]),
    ]

    positions, values, labels, colors = [], [], [], []
    group_info = []
    x = 0.0
    for title, color, points in groups:
        start = x
        for label, group in points:
            if group not in stats:
                continue
            stat = stats[group]
            positions.append(x)
            labels.append(label)
            values.append(stat["mean"])
            colors.append(color)
            x += 1.0
        group_info.append((start, x - 1.0, title, color))
        x += 0.75

    fig, ax = plt.subplots(figsize=(15.5, 6.8))
    fig.subplots_adjust(bottom=0.29, top=0.88, left=0.060, right=0.99)
    ax.bar(positions, values, width=0.78, color=colors, edgecolor="white",
           linewidth=0.7, zorder=2)
    for pos, value in zip(positions, values):
        ax.text(pos, value + 0.006, "{:.4f}".format(value),
                ha="center", va="bottom", fontsize=9.2, color=INK, zorder=4)

    ax.axhline(0.1450, color=INK_2, linestyle="--", linewidth=1.0,
               alpha=0.45, zorder=1)
    for start, end, title, color in group_info:
        ax.hlines(0.215, start + 0.05, end - 0.05, color=color,
                  linewidth=3.0, clip_on=False)
        ax.text((start + end) / 2.0, 0.222, title, ha="center",
                va="bottom", fontsize=12.0, color=INK, clip_on=False)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=11.0,
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_ylim(0, 0.24)
    ax.set_ylabel("val RMSE (m)", fontsize=12.0)
    ax.set_title("Parameter sensitivity (absolute val RMSE)",
                 loc="left", fontsize=14.5)
    style_axes(ax, grid_axis="y")
    save(fig, out_dir / "ablation" / "sensitivity")


def plot_all_ablations(stats: dict, out_dir: Path) -> None:
    """One horizontal bar chart with every ablation run, including sensitivity."""
    items = [
        ("baseline", "ab_base", "baseline", False),
        ("no_aug", "ab_aug_none", "single", False),
        ("sparse (unstable)", "ab_inv_sparse", "single", True),
        ("U-Net", "ab_struct_skip", "single", False),
        ("no_aug+sparse (unstable)", "ab_final_none_sparse", "combo", True),
        ("no_aug+U-Net", "ab_final_none_skip", "combo", False),
        ("sparse+U-Net", "ab_final_aug_sparse_skip", "combo", False),
        ("no_aug+sparse+U-Net (lr=0.01)",
         "ab_final_none_sparse_skip", "combo", False),
        ("no_aug+sparse+U-Net (lr=0.005)", "ab_sens_lr005", "sensitivity", False),
        ("no_aug+sparse+U-Net (batch=16, lr=0.01)",
         "ab_sens_batch16", "sensitivity", False),
        ("no_aug+sparse+U-Net (20 ep, lr=0.01)",
         "ab_sens_epochs20", "sensitivity", False),
        ("no_aug+sparse+U-Net (lr=0.02, final)",
         "ab_sens_lr02", "final", False),
    ]
    colors = {
        "baseline": "#666666",
        "single": "#9dc8f7",
        "combo": "#519ced",
        "sensitivity": "#f47230",
        "final": "#0e3d7e",
    }

    data = []
    for label, group, category, unstable in items:
        if group not in stats:
            continue
        value = stats[group]["mean"]
        data.append((value, label, category, unstable))
    data.sort(key=lambda row: row[0])  # best at the top after invert

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    fig.subplots_adjust(left=0.36, right=0.98, top=0.90, bottom=0.10)
    y = np.arange(len(data))
    values = [row[0] for row in data]
    for yi, (value, label, category, unstable) in zip(y, data):
        ax.barh(yi, value, height=0.62, color=colors[category],
                edgecolor=STATUS["critical"] if unstable else "white",
                linewidth=0.8 if unstable else 0.7,
                hatch="///" if unstable else None, zorder=2)
        ax.text(value + 0.004, yi, "{:.4f}".format(value),
                va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.42)
    ax.set_xlabel("image RMSE (m)", fontsize=10)
    ax.set_title("All ablation experiments (image RMSE, lower is better)",
                 loc="left", fontsize=13)
    style_axes(ax, grid_axis="x")

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[key], label=label)
        for key, label in [
            ("baseline", "baseline"),
            ("single", "single factor"),
            ("combo", "combination"),
            ("sensitivity", "sensitivity"),
            ("final", "final"),
        ]
    ]
    ax.legend(handles=handles, loc="upper right")

    fig.canvas.draw()
    for yi, (value, label, category, unstable) in zip(y, data):
        y_disp = ax.transData.transform((0, yi))[1]
        y_fig = fig.transFigure.inverted().transform((0, y_disp))[1]
        fig.text(0.08, y_fig, label, ha="left", va="center",
                 fontsize=8.5, color=INK_2)
    save(fig, out_dir / "ablation" / "all_ablations")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Batch-1 ablation figures")
    parser.add_argument("--root", default="runs/results")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only", nargs="*",
                        default=["v1", "v2", "v3", "v4", "v5", "v6"],
                        choices=["v1", "v2", "v3", "v4", "v5", "v6"])
    args = parser.parse_args(argv)

    apply_style()
    repo_root = Path(__file__).resolve().parents[1]
    root = (repo_root / args.root).resolve()
    out_dir = (repo_root / args.out).resolve()
    rows = load_rows(root)
    if not rows:
        print("No runs found under {}".format(root))
        return 1
    stats = aggregate(rows)
    print("Loaded {} run rows ({} configs) from {}".format(
        len(rows), len(stats), root))

    wanted = set(args.only)
    if "v1" in wanted:
        plot_forest(repo_root, stats, out_dir)
        print("V1 forest plots  -> {}".format(out_dir / "ablation"))
    if "v2" in wanted:
        plot_interaction(stats, out_dir)
        print("V2 interaction   -> {}".format(out_dir / "final_combo"))
    if "v3" in wanted:
        plot_seed_spread(stats, rows, out_dir)
        print("V3 seed spread   -> {}".format(out_dir / "ablation"))
    if "v4" in wanted:
        plot_curves(root, rows, out_dir)
        print("V4 curves        -> {}".format(out_dir / "curves"))
    if "v5" in wanted:
        plot_all_ablations(stats, out_dir)
        print("V5 all ablations -> {}".format(out_dir / "ablation"))
    if "v6" in wanted:
        plot_sensitivity(stats, out_dir)
        print("V6 sensitivity   -> {}".format(out_dir / "ablation"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
