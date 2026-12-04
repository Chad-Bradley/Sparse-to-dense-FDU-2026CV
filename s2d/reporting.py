"""读取已完成实验的公共工具：只认 summary.json 里 status=completed 的 run。"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

GROUP_PREFIXES = (
    ("ab_base", "baseline"),
    ("ab_loss_", "loss"),
    ("ab_aug_", "augmentation"),
    ("ab_up_", "upsampling"),
    ("ab_inv_", "invalid_points"),
    ("ab_struct_", "network"),
    ("ab_final_", "final_combo"),
    ("ab_edge_", "edge"),
    ("ab_sens_", "sensitivity"),
    ("ab_paper", "paper_protocol"),
    ("ab_samp_", "sampling"),
    ("ab_parity_", "parity"),
)

GROUP_ORDER = [
    "baseline", "loss", "augmentation", "upsampling",
    "invalid_points", "network", "final_combo", "edge", "sensitivity",
    "paper_protocol", "sampling", "parity", "other",
]

METRIC_COLUMNS = [
    "epoch", "lr", "stage", "epoch_seconds",
    "train_loss", "train_rmse", "train_absrel",
    "val_rmse", "val_absrel", "val_mae", "val_lg10",
    "val_delta1", "val_delta2", "val_delta3",
]

CONFIG_FIELDS = [
    "arch", "decoder", "modality", "num_samples", "sparsifier",
    "criterion", "invalid_mode", "learned_upsample",
    "multiscale", "unet_skips", "refiner", "prop_kernel", "prop_steps",
    "preserve_sparse", "depth_noise_std", "translate_px", "color_jitter",
    "lighting_std", "rgb_normalize", "geo_resize_height", "geo_rotate_deg",
    "resize_interpolation", "depth_resize_interpolation", "batch_size", "epochs", "lr",
    "lr_step", "lr_gamma", "nesterov", "weight_decay", "clip_grad_norm",
    "loss_edge_weight", "loss_gradient_weight", "loss_edge_threshold",
    "edge_residual", "edge_residual_hidden", "high_res_head",
    "seed", "val_sampling_seed",
]


@dataclass
class RunData:
    path: Path
    name: str
    group: str
    config: dict
    summary: dict
    metrics: list


def group_of(name: str) -> str:
    for prefix, group in GROUP_PREFIXES:
        if name.startswith(prefix):
            return group
    return "other"


def base_config_of(name: str) -> str:
    """把 ab_loss_l1_sd0_1 归并到 ab_loss_l1。"""
    return re.sub(r"_sd\d+(?:_\d+)?$", "", name)


def _read_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_metrics(path: Path) -> list:
    if not path.is_file():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if key == "stage":
                    row[key] = value
                    continue
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    row[key] = float("nan")
            rows.append(row)
    return rows


def load_run(run_dir: Path):
    """返回 RunData；未完成、缺 summary/metrics 的 run 返回 None。"""
    summary = _read_json(run_dir / "summary.json")
    if not summary or summary.get("status") != "completed":
        return None
    metrics = load_metrics(run_dir / "metrics.csv")
    if not metrics:
        return None
    config = _read_json(run_dir / "config.json") or {}
    return RunData(
        path=run_dir,
        name=run_dir.name,
        group=group_of(run_dir.name),
        config=config,
        summary=summary,
        metrics=metrics,
    )


def iter_completed_runs(root, groups=None):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError("实验目录不存在: {}".format(root))
    wanted = None
    if groups:
        wanted = {g.lower() for g in groups}
    runs = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path.name.startswith("_"):
            continue
        run = load_run(path)
        if run is None:
            continue
        if wanted and run.group.lower() not in wanted:
            continue
        runs.append(run)
    runs.sort(key=lambda r: (GROUP_ORDER.index(r.group), base_config_of(r.name), r.name))
    return runs


def best_row(run: RunData, key: str = "val_rmse"):
    valid = [row for row in run.metrics
             if isinstance(row.get(key), float) and math.isfinite(row[key])]
    return min(valid, key=lambda row: row[key]) if valid else None
