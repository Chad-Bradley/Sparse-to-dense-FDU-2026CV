"""汇总已完全跑完（summary.json: completed）的消融实验。

输出：
    <output-dir>/summary.csv   一行一个 run，含 best/final 指标与关键配置
    <output-dir>/summary.md    按实验组分类的 Markdown 表格

用法：
    python -m scripts.summarize_runs
    python -m scripts.summarize_runs --root runs/ablations --groups loss network
"""

from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

from s2d.reporting import (CONFIG_FIELDS, GROUP_ORDER, RunData, best_row,
                           iter_completed_runs)

REPO_ROOT = Path(__file__).resolve().parents[1]

GROUP_LABELS = {
    "baseline": "基线",
    "loss": "损失函数",
    "augmentation": "数据增强",
    "upsampling": "上采样",
    "invalid_points": "无效点处理",
    "network": "网络结构",
    "final_combo": "最终组合",
    "edge": "边界微调",
    "sensitivity": "参数敏感性",
    "paper_protocol": "论文协议",
    "sampling": "采样",
    "parity": "实现对照",
    "other": "其他",
}

CSV_FIELDS = [
    "group", "run", "seed", "epochs_run", "best_epoch",
    "best_val_rmse", "last_val_rmse", "last_val_absrel", "last_val_delta1",
    "last_train_loss", "total_minutes", "setting",
] + CONFIG_FIELDS


def _num(value, default=float("nan")):
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return default


def _fmt(value, digits=4):
    value = _num(value)
    return "-" if math.isnan(value) else "{:.{}f}".format(value, digits)


def setting_summary(cfg: dict) -> str:
    parts = [
        str(cfg.get("decoder", "?")),
        str(cfg.get("criterion", "?")),
        "n={}".format(cfg.get("num_samples", "?")),
    ]
    if cfg.get("invalid_mode", "zero") != "zero":
        parts.append(str(cfg["invalid_mode"]))
    if cfg.get("learned_upsample"):
        parts.append("learned")
    if cfg.get("multiscale", "none") != "none":
        parts.append(str(cfg["multiscale"]))
    if cfg.get("unet_skips"):
        parts.append("unet-skips")
    if cfg.get("refiner", "none") != "none":
        parts.append(str(cfg["refiner"]))
    if cfg.get("sparsifier", "uniform") != "uniform":
        parts.append(str(cfg["sparsifier"]))
    if cfg.get("nesterov"):
        parts.append("nesterov")
    if cfg.get("resize_interpolation", "nearest") != "nearest":
        parts.append(str(cfg["resize_interpolation"]))
    if cfg.get("geo_resize_height", 250.0) != 250.0 \
       or cfg.get("geo_rotate_deg", 5.0) != 5.0:
        parts.append("geo{}/{}deg".format(
            cfg.get("geo_resize_height"), cfg.get("geo_rotate_deg")))
    if cfg.get("batch_size", 8) != 8 or cfg.get("epochs", 15) != 15:
        parts.append("b{}/e{}".format(cfg.get("batch_size"), cfg.get("epochs")))
    if cfg.get("loss_edge_weight") or cfg.get("loss_gradient_weight"):
        parts.append("edge-e{}/g{}".format(
            cfg.get("loss_edge_weight"), cfg.get("loss_gradient_weight")))
    if cfg.get("edge_residual"):
        parts.append("edge-head")
    if cfg.get("high_res_head"):
        parts.append("high-res-head")
    return " ".join(parts)


def run_row(run: RunData) -> dict:
    best = best_row(run) or run.metrics[-1]
    last = run.metrics[-1]
    total_seconds = _num(run.summary.get("total_seconds"), 0.0)

    row = {
        "group": run.group,
        "run": run.name,
        "seed": run.config.get("seed", ""),
        "epochs_run": len(run.metrics),
        "best_epoch": int(best.get("epoch", 0)),
        "best_val_rmse": _num(best.get("val_rmse")),
        "last_val_rmse": _num(last.get("val_rmse")),
        "last_val_absrel": _num(last.get("val_absrel")),
        "last_val_delta1": _num(last.get("val_delta1")),
        "last_train_loss": _num(last.get("train_loss")),
        "total_minutes": round(total_seconds / 60.0, 2),
        "setting": setting_summary(run.config),
    }
    for field in CONFIG_FIELDS:
        row[field] = run.config.get(field, "")
    return row


def write_csv(rows, path: Path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows, path: Path):
    groups = []
    for group in GROUP_ORDER:
        group_rows = [row for row in rows if row["group"] == group]
        if group_rows:
            groups.append((group, group_rows))

    lines = [
        "# 消融实验汇总（仅 completed）",
        "",
        "生成时间：{}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "",
        "共 {} 个 run。".format(len(rows)),
        "",
    ]
    for group, group_rows in groups:
        lines += [
            "## {}（{}）".format(GROUP_LABELS.get(group, group), len(group_rows)),
            "",
            "| run | seed | epochs | best epoch | best val RMSE | "
            "last val RMSE | last AbsRel | last δ1 | minutes | setting |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for row in group_rows:
            lines.append(
                "| {run} | {seed} | {epochs_run} | {best_epoch} | {best_val_rmse} "
                "| {last_val_rmse} | {last_val_absrel} | {last_val_delta1} "
                "| {total_minutes} | {setting} |".format(
                    run=row["run"], seed=row["seed"], epochs_run=row["epochs_run"],
                    best_epoch=row["best_epoch"],
                    best_val_rmse=_fmt(row["best_val_rmse"]),
                    last_val_rmse=_fmt(row["last_val_rmse"]),
                    last_val_absrel=_fmt(row["last_val_absrel"]),
                    last_val_delta1=_fmt(row["last_val_delta1"]),
                    total_minutes=row["total_minutes"],
                    setting=row["setting"],
                ))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT / "runs" / "ablations"))
    parser.add_argument("--output-dir", default="",
                        help="默认 <root>/_summary")
    parser.add_argument("--groups", nargs="*", default=None,
                        help="只汇总这些组，例如 loss network")
    args = parser.parse_args(argv)

    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "_summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = iter_completed_runs(root, groups=args.groups)
    if not runs:
        print("没有找到已完成的 run（summary.json 里 status=completed）。")
        return 1

    rows = [run_row(run) for run in runs]
    csv_path = output_dir / "summary.csv"
    md_path = output_dir / "summary.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)

    counts = {}
    for row in rows:
        counts[row["group"]] = counts.get(row["group"], 0) + 1
    print("已完成 run: {}".format(len(rows)))
    for group in GROUP_ORDER:
        if group in counts:
            print("  {:<14s} {}".format(group, counts[group]))
    print("汇总 CSV : {}".format(csv_path))
    print("汇总 MD  : {}".format(md_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
