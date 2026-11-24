"""为已完成实验绘制训练曲线。

深度回归没有分类 accuracy；这里把 `val_delta1`（δ1）当作 accuracy 类指标。
默认画：
    train_loss / val_rmse / val_absrel / val_delta1

只读取 summary.json 里 status=completed 的 run。

输出：
    <output-dir>/<run>.png              每个 run 一张多面板图
    <output-dir>/overview_<metric>.png  同一指标的所有 run 小多图

用法：
    python -m scripts.plot_curves
    python -m scripts.plot_curves --groups loss network
    python -m scripts.plot_curves --metrics train_loss val_rmse
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from s2d.reporting import (METRIC_COLUMNS, iter_completed_runs)

REPO_ROOT = Path(__file__).resolve().parents[1]

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

METRIC_LABELS = {
    "train_loss": "train loss",
    "train_rmse": "train RMSE",
    "train_absrel": "train AbsRel",
    "val_rmse": "val RMSE",
    "val_absrel": "val AbsRel",
    "val_mae": "val MAE",
    "val_lg10": "val lg10",
    "val_delta1": "val δ1 (higher is better)",
    "val_delta2": "val δ2",
    "val_delta3": "val δ3",
}

PLOTTABLE_METRICS = [c for c in METRIC_COLUMNS
                     if c not in ("epoch", "lr", "stage", "epoch_seconds")]

DEFAULT_METRICS = ["train_loss", "val_rmse", "val_absrel", "val_delta1"]


def _color(metric: str) -> str:
    return TRAIN_COLOR if metric.startswith("train_") else VAL_COLOR


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(SECONDARY)
    ax.yaxis.label.set_color(SECONDARY)


def _series(run, metric):
    xs, ys = [], []
    for row in run.metrics:
        y = row.get(metric)
        if isinstance(y, float) and math.isfinite(y):
            xs.append(row.get("epoch"))
            ys.append(y)
    return xs, ys


def plot_run(run, metrics, output_dir: Path, dpi: int):
    ncols = 2
    nrows = max(1, int(math.ceil(len(metrics) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.2 * nrows),
                             squeeze=False, facecolor=SURFACE)
    for index, metric in enumerate(metrics):
        ax = axes[index // ncols][index % ncols]
        xs, ys = _series(run, metric)
        if xs:
            ax.plot(xs, ys, color=_color(metric), linewidth=2)
        ax.set_title(METRIC_LABELS.get(metric, metric), color=INK, fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        _style(ax)
    for index in range(len(metrics), nrows * ncols):
        axes[index // ncols][index % ncols].set_visible(False)

    fig.suptitle(run.name, color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = output_dir / "{}.png".format(run.name)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_overview(runs, metric, output_dir: Path, dpi: int):
    ncols = min(4, max(1, len(runs)))
    nrows = max(1, int(math.ceil(len(runs) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.8 * nrows),
                             squeeze=False, facecolor=SURFACE)
    for index, run in enumerate(runs):
        ax = axes[index // ncols][index % ncols]
        xs, ys = _series(run, metric)
        if xs:
            ax.plot(xs, ys, color=_color(metric), linewidth=1.6)
        ax.set_title(run.name, color=INK, fontsize=8)
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=8)
        _style(ax)
    for index in range(len(runs), nrows * ncols):
        axes[index // ncols][index % ncols].set_visible(False)

    fig.suptitle(METRIC_LABELS.get(metric, metric), color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = output_dir / "overview_{}.png".format(metric)
    fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT / "runs" / "ablations"))
    parser.add_argument("--output-dir", default="",
                        help="默认 <root>/_curves")
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS,
                        choices=PLOTTABLE_METRICS)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--no-per-run", action="store_true",
                        help="不生成每个 run 的单图")
    parser.add_argument("--no-overview", action="store_true",
                        help="不生成按指标的小多图")
    args = parser.parse_args(argv)

    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "_curves"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = iter_completed_runs(root, groups=args.groups)
    if not runs:
        print("没有找到已完成的 run（summary.json 里 status=completed）。")
        return 1

    made = 0
    if not args.no_per_run:
        for run in runs:
            plot_run(run, args.metrics, output_dir, args.dpi)
            made += 1
    if not args.no_overview:
        for metric in args.metrics:
            plot_overview(runs, metric, output_dir, args.dpi)
            made += 1

    print("已完成 run: {}".format(len(runs)))
    print("输出目录  : {}".format(output_dir))
    print("生成图片  : {}".format(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
