"""Batch-1 boundary / failure figures (V5, V6, V7, V9).

All inputs are the CSV/JSON files produced by ``scripts/analyze.py`` and
``scripts/evaluate.py``; no checkpoint is required.

    python -m scripts.plot_analysis
    python -m scripts.plot_analysis --analysis-dir runs/results/<run>/analysis/val/best.pth
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._plot_style import (DEFAULT_OUT, INK, INK_2, NEUTRAL, SERIES,
                                 STATUS, apply_style, save, style_axes)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = REPO_ROOT / "runs" / "results" / "ab_sens_lr02_sd1"
DEFAULT_ANALYSIS = DEFAULT_RUN / "analysis" / "val" / "best.pth"


def _read_csv(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k: (v if k == "stage" else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def _read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pooled_rmse(rows) -> float:
    n = sum(row["n"] for row in rows)
    ss = sum(row["n"] * row["rmse"] ** 2 for row in rows)
    return math.sqrt(ss / n) if n else float("nan")


def _pooled_mean(rows, key: str) -> float:
    n = sum(row["n"] for row in rows)
    return sum(row["n"] * row[key] for row in rows) / n if n else float("nan")


# ---------------------------------------------------------------------------
# V5: stratified boundary / texture
# ---------------------------------------------------------------------------

def plot_stratified(analysis_dir: Path, out_dir: Path) -> None:
    boundary = _read_csv(analysis_dir / "boundary.csv")
    texture = _read_csv(analysis_dir / "texture.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4))
    specs = [
        (boundary, "Boundary: GT depth gradient",
         "GT gradient bin upper edge (m/px, log)"),
        (texture, "Texture: RGB local variance",
         "local-variance bin upper edge (log)"),
    ]
    for col, (rows, title, xlabel) in enumerate(specs):
        x = np.array([row["hi"] for row in rows], dtype=float)
        rmse = np.array([row["rmse"] for row in rows], dtype=float)
        absrel = np.array([row["absrel"] for row in rows], dtype=float)

        ax = axes[0][col]
        ax.plot(x, rmse, "-o", color=SERIES[0], markersize=5)
        pooled = _pooled_rmse(rows)
        ax.axhline(pooled, color=NEUTRAL, linestyle="--", linewidth=1.0)
        ax.text(x[0], pooled, " pooled {:.3f}".format(pooled), va="bottom",
                fontsize=7.5, color=INK_2)
        ax.annotate("{:.3f}".format(rmse[-1]), xy=(x[-1], rmse[-1]),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=8, color=SERIES[0], va="center")
        ax.set_xscale("log")
        xlim = (x[x > 0].min() * 0.7, x.max() * 1.8)
        ax.set_xlim(*xlim)
        ax.set_ylabel("RMSE (m)")
        ax.set_title(title, loc="left")
        style_axes(ax)

        ax = axes[1][col]
        ax.plot(x, absrel, "-o", color=SERIES[0], markersize=5)
        pooled = _pooled_mean(rows, "absrel")
        ax.axhline(pooled, color=NEUTRAL, linestyle="--", linewidth=1.0)
        ax.text(x[0], pooled, " pooled {:.4f}".format(pooled), va="bottom",
                fontsize=7.5, color=INK_2)
        ax.annotate("{:.4f}".format(absrel[-1]), xy=(x[-1], absrel[-1]),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=8, color=SERIES[0], va="center")
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("AbsRel")
        style_axes(ax)

    fig.suptitle("Error stratified by GT boundary strength and RGB texture "
                 "(final model, val)", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out_dir / "analysis" / "stratified_boundary_texture")


# ---------------------------------------------------------------------------
# V6: boundary threshold sweep
# ---------------------------------------------------------------------------

def plot_thresholds(analysis_dir: Path, out_dir: Path) -> None:
    rows = _read_csv(analysis_dir / "boundary_thresholds.csv")
    rows.sort(key=lambda row: row["threshold"])
    x = np.array([row["threshold"] for row in rows])
    b_rmse = np.array([row["boundary_rmse"] for row in rows])
    f_rmse = np.array([row["flat_rmse"] for row in rows])
    ratio = np.array([row["boundary_ratio"] for row in rows])

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax = axes[0]
    ax.plot(x, b_rmse, "-o", color=SERIES[0], label="boundary")
    ax.plot(x, f_rmse, "-o", color=SERIES[1], label="flat")
    ax.axvline(0.5, color=NEUTRAL, linestyle="--", linewidth=1.0)
    ax.annotate("threshold = 0.5", xy=(0.5, b_rmse.max()),
                xytext=(5, -12), textcoords="offset points",
                fontsize=8, color=INK_2)
    ratio_at = next(row for row in rows if row["threshold"] == 0.5)
    ax.annotate("boundary / flat = {:.2f}x".format(
                    ratio_at["boundary_rmse"] / ratio_at["flat_rmse"]),
                xy=(0.53, ratio_at["boundary_rmse"] * 0.99),
                fontsize=8, color=INK_2, va="top")
    ax.annotate("{:.3f}".format(b_rmse[-1]), xy=(x[-1], b_rmse[-1]),
                xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=SERIES[0], va="center")
    ax.annotate("{:.3f}".format(f_rmse[-1]), xy=(x[-1], f_rmse[-1]),
                xytext=(5, 0), textcoords="offset points",
                fontsize=8, color=SERIES[1], va="center")
    ax.set_ylabel("RMSE (m)")
    ax.set_title("Boundary vs flat error under different GT-gradient "
                 "thresholds", loc="left")
    style_axes(ax)
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(x, ratio * 100.0, "-o", color=SERIES[0])
    ax.axvline(0.5, color=NEUTRAL, linestyle="--", linewidth=1.0)
    ax.set_xlabel("GT Sobel gradient threshold (m/px)")
    ax.set_ylabel("boundary pixels (%)")
    style_axes(ax)
    fig.tight_layout()
    save(fig, out_dir / "analysis" / "threshold_sweep")


# ---------------------------------------------------------------------------
# V7: error tail
# ---------------------------------------------------------------------------

def plot_error_tail(error_json: Path, out_dir: Path) -> None:
    data = _read_json(error_json)
    share = data["topk_squared_error_share"]
    ks = [float(key.replace("top_", "").replace("pct", "")) for key in share]
    order = np.argsort(ks)
    ks = np.array(ks)[order]
    shares = np.array([share[key] for key in share])[order] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    ax.plot(ks, shares, "-o", color=SERIES[0], markersize=6)
    for k, s in zip(ks, shares):
        ax.annotate("{:.1f}%".format(s), xy=(k, s), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=SERIES[0])
    ax.axhline(50, color=NEUTRAL, linestyle="--", linewidth=1.0)
    ax.text(ks[-1], 51, "50% of squared error", ha="right", va="bottom",
            fontsize=7.5, color=INK_2)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels(["{:g}".format(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("top-k% boundary pixels (log)")
    ax.set_ylabel("share of squared error (%)")
    ax.set_ylim(0, 75)
    ax.set_title("Squared-error concentration", loc="left")
    style_axes(ax)

    ax = axes[1]
    q = data["quantiles_abs"]
    labels = list(q.keys())
    values = np.array([q[key] for key in labels])
    y = np.arange(len(labels))
    ax.hlines(y, 0.1, values, color="#d9d9d9", linewidth=3)
    ax.plot(values, y, "o", color=SERIES[0], markersize=6)
    for yi, value in zip(y, values):
        ax.annotate("{:.2f} m".format(value), xy=(value, yi),
                    xytext=(5, 0), textcoords="offset points", fontsize=8,
                    color=INK_2, va="center")
    ax.axvline(0.1, color=NEUTRAL, linestyle="--", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.1, max(values) * 1.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("absolute boundary error (m, log)")
    ax.set_title("Error quantiles ({:.1%} > 0.1 m)".format(
                     data["fraction_abs_gt"]["0.1m"]), loc="left")
    style_axes(ax, grid_axis="x")

    fig.suptitle("Boundary error is tail-dominated (final model, "
                 "threshold=0.5)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out_dir / "analysis" / "error_tail")


# ---------------------------------------------------------------------------
# V9: per-image failure distribution
# ---------------------------------------------------------------------------

def _read_per_image(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append({k: (v if k in ("file",) else float(v))
                         for k, v in row.items()})
    return rows


def plot_per_image(per_image: Path, out_dir: Path) -> None:
    rows = _read_per_image(per_image)
    rmse = np.array([row["rmse"] for row in rows])
    far = np.array([row["target_max"] for row in rows])
    order = np.argsort(rmse)[::-1]
    worst = [rows[i] for i in order[:10]]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ax.hist(rmse, bins=40, color=SERIES[0], edgecolor="white",
            linewidth=0.5)
    median = float(np.median(rmse))
    ax.axvline(median, color=STATUS["critical"], linestyle="--",
               linewidth=1.2)
    ax.annotate("median {:.3f}".format(median), xy=(median, ax.get_ylim()[1]),
                xytext=(5, -12), textcoords="offset points", fontsize=8,
                color=STATUS["critical"])
    ax.set_xlabel("per-image RMSE (m)")
    ax.set_ylabel("images")
    ax.set_title("Per-image RMSE distribution", loc="left")
    style_axes(ax)

    ax = axes[1]
    ax.scatter(far, rmse, s=14, color=SERIES[0], alpha=0.65,
               edgecolor="none", label="image")
    top = order[:10]
    ax.scatter(far[top], rmse[top], s=42, marker="X",
               color=STATUS["critical"], edgecolor="white", linewidth=0.6,
               zorder=3, label="top-10 worst")
    # label only the single worst; the full top-10 goes to worst_images.csv
    i = top[0]
    ax.annotate("worst: idx {}  ({:.3f} m)".format(
                    int(rows[i]["index"]), rmse[i]),
                xy=(far[i], rmse[i]), xytext=(6, 6),
                textcoords="offset points", fontsize=7.5,
                color=STATUS["critical"])
    ax.set_xlabel("max GT depth in image (m)")
    ax.set_ylabel("per-image RMSE (m)")
    ax.set_title("Error grows with scene depth range", loc="left")
    style_axes(ax)
    ax.legend(loc="upper left")

    fig.suptitle("Failure distribution on the 654 validation images "
                 "(final model)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out_dir / "per_image" / "failure_distribution")

    path = out_dir / "tables" / "worst_images.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["index", "rmse", "absrel", "mae", "target_max", "file"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(worst)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Batch-1 analysis figures")
    parser.add_argument("--analysis-dir", default=str(DEFAULT_ANALYSIS))
    parser.add_argument("--error-json", default="")
    parser.add_argument("--per-image", default=str(DEFAULT_RUN / "per_image_best.csv"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only", nargs="*", default=["v5", "v6", "v7", "v9"],
                        choices=["v5", "v6", "v7", "v9"])
    args = parser.parse_args(argv)

    apply_style()
    analysis_dir = Path(args.analysis_dir)
    out_dir = (REPO_ROOT / args.out).resolve() if not Path(args.out).is_absolute() \
        else Path(args.out)
    error_json = Path(args.error_json) if args.error_json else (
        DEFAULT_RUN / "val" / "best.pth" / "boundary_error_distribution.json")
    per_image = Path(args.per_image)

    wanted = set(args.only)
    if "v5" in wanted:
        plot_stratified(analysis_dir, out_dir)
        print("V5 stratified -> {}".format(out_dir / "analysis"))
    if "v6" in wanted:
        plot_thresholds(analysis_dir, out_dir)
        print("V6 threshold  -> {}".format(out_dir / "analysis"))
    if "v7" in wanted:
        plot_error_tail(error_json, out_dir)
        print("V7 error tail -> {}".format(out_dir / "analysis"))
    if "v9" in wanted:
        plot_per_image(per_image, out_dir)
        print("V9 per-image  -> {}".format(out_dir / "per_image"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
