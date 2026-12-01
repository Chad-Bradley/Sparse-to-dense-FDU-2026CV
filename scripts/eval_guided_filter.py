"""E1：RGB-guided filter 后处理评估。

不重新训练，只对模型输出做 guided filter，扫描 radius / eps，
同时报告全局指标和边界指标：

    image RMSE / AbsRel / MAE / lg10 / δ1-3
    pixel RMSE / AbsRel
    boundary / flat RMSE（固定 GT 梯度阈值）
    boundary outlier rate（边界像素 |pred-gt| > 0.1m）
    negative rate（预测 < 0 的有效像素比例）

用法：

    python -m scripts.eval_guided_filter \
        --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar \
        --radii 4,8,16 --eps 1e-4,1e-3,1e-2

输出：

    <checkpoint 目录>/guided_filter/<split>/<checkpoint名>/
        guided_filter_sweep.csv
        guided_filter_summary.json
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from s2d.analysis import gradient_magnitude, rgb_to_gray, threshold_metrics
from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from s2d.metrics import MetricAccumulator
from s2d.models.factory import build_model
from s2d.postprocess import guided_filter
from s2d.utils import save_json


def parse_args():
    p = argparse.ArgumentParser(description="E1 guided filter 评估")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--data-root", default="")
    p.add_argument("--output-dir", default="",
                   help="默认 <checkpoint 目录>/guided_filter/<split>/<checkpoint名>")
    p.add_argument("--prediction", default="refined",
                   choices=["refined", "coarse"])
    p.add_argument("--radii", default="4,8,16")
    p.add_argument("--eps", default="1e-4,1e-3,1e-2")
    p.add_argument("--boundary-threshold", type=float, default=0.5,
                   help="GT Sobel 梯度阈值；E0 里 0.5 对应约 8% 边界像素")
    p.add_argument("--boundary-outlier-m", type=float, default=0.1,
                   help="边界像素 |pred-gt| 超过该值记为 outlier（默认 0.1m）")
    p.add_argument("--clip-min", type=float, default=0.0,
                   help="后处理深度下限；默认 0，避免负深度")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def parse_float_list(text):
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def build_combos(radii, epsilons):
    combos = [{"name": "baseline", "radius": 0, "eps": 0.0}]
    for radius in radii:
        for eps in epsilons:
            combos.append({
                "name": "gf_r{:g}_e{:g}".format(radius, eps),
                "radius": int(radius),
                "eps": float(eps),
            })
    return combos


def rgb_guide(inp, cfg):
    """从模型输入里取 RGB，还原到 [0,1] 后转灰度。"""
    if cfg.modality == "d":
        raise ValueError("modality=d 没有 RGB，不能做 guided filter")
    rgb = inp[0, :3].permute(1, 2, 0).cpu().numpy()
    if cfg.rgb_normalize:
        rgb = rgb * IMAGENET_STD + IMAGENET_MEAN
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb_to_gray(rgb)


def pooled_boundary(stats):
    n_valid = sum(s["n_valid"] for s in stats)
    n_boundary = sum(s["n_boundary"] for s in stats)
    n_flat = sum(s["n_flat"] for s in stats)

    def pooled(key, n_key, root=False):
        n = sum(s[n_key] for s in stats)
        if n == 0:
            return float("nan")
        if root:
            total = sum(
                (s[key] ** 2) * s[n_key]
                for s in stats if np.isfinite(s[key])
            )
            return float(np.sqrt(total / n))
        total = sum(
            s[key] * s[n_key]
            for s in stats if np.isfinite(s[key])
        )
        return float(total / n)

    b_rmse = [s["boundary_rmse"] for s in stats
              if np.isfinite(s["boundary_rmse"])]
    return {
        "n_valid": n_valid,
        "n_boundary": n_boundary,
        "n_flat": n_flat,
        "boundary_ratio": (
            float(n_boundary) / n_valid if n_valid else float("nan")),
        "boundary_rmse": pooled("boundary_rmse", "n_boundary", root=True),
        "boundary_absrel": pooled("boundary_absrel", "n_boundary"),
        "boundary_mae": pooled("boundary_mae", "n_boundary"),
        "flat_rmse": pooled("flat_rmse", "n_flat", root=True),
        "flat_absrel": pooled("flat_absrel", "n_flat"),
        "flat_mae": pooled("flat_mae", "n_flat"),
        "image_boundary_rmse_mean": (
            float(np.mean(b_rmse)) if b_rmse else float("nan")),
        "image_boundary_rmse_std": (
            float(np.std(b_rmse, ddof=1)) if len(b_rmse) > 1
            else float("nan")),
    }


def save_csv(path, rows):
    fields = [
        "name", "radius", "eps",
        "image_rmse", "image_absrel", "image_mae", "image_lg10",
        "image_delta1", "image_delta2", "image_delta3",
        "pixel_rmse", "pixel_absrel",
        "boundary_ratio", "boundary_rmse", "boundary_absrel", "boundary_mae",
        "flat_rmse", "flat_absrel", "flat_mae",
        "image_boundary_rmse_mean", "image_boundary_rmse_std",
        "boundary_outlier_rate", "negative_rate",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    radii = parse_float_list(args.radii)
    epsilons = parse_float_list(args.eps)
    combos = build_combos(radii, epsilons)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    data_root = args.data_root or cfg.data_root
    ckpt_path = Path(args.checkpoint).resolve()
    out_dir = (Path(args.output_dir) if args.output_dir
               else ckpt_path.parent / "guided_filter" / args.split / ckpt_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    dataset = NYUDataset(
        os.path.join(data_root, args.split), split=args.split,
        modality=cfg.modality, num_samples=cfg.num_samples,
        max_depth=cfg.max_depth, sparsifier=cfg.sparsifier,
        output_size=cfg.output_size,
        rgb_normalize=cfg.rgb_normalize, lighting_std=cfg.lighting_std,
        resize_interpolation=getattr(cfg, "resize_interpolation", "nearest"),
        depth_resize_interpolation=getattr(
            cfg, "depth_resize_interpolation", "nearest"),
        val_sampling_seed=cfg.val_sampling_seed,
        augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    accs = {}
    boundary_stats = {}
    outlier_counts = {}
    negative_counts = {}
    for combo in combos:
        accs[combo["name"]] = {
            "image": MetricAccumulator("image"),
            "pixel": MetricAccumulator("pixel"),
        }
        boundary_stats[combo["name"]] = []
        outlier_counts[combo["name"]] = [0, 0]      # count, boundary pixels
        negative_counts[combo["name"]] = [0, 0]     # count, valid pixels

    print("=> checkpoint: {}".format(args.checkpoint))
    print("   {} 张 {} 图 | threshold={} | combos={}".format(
        len(dataset), args.split, args.boundary_threshold, len(combos)))

    with torch.no_grad():
        for image_idx, (inp, tgt) in enumerate(loader):
            inp = inp.to(device, non_blocking=True)
            pred_t = model.forward_outputs(inp)[args.prediction]
            pred = pred_t[0, 0].cpu().numpy()
            gt = tgt[0, 0].cpu().numpy()
            guide = rgb_guide(inp, cfg)
            score = gradient_magnitude(gt)

            valid = gt > 0
            boundary = valid & (score >= float(args.boundary_threshold))
            n_valid = int(valid.sum())
            n_boundary = int(boundary.sum())

            for combo in combos:
                name = combo["name"]
                if name == "baseline":
                    q = pred.copy()
                else:
                    q = guided_filter(guide, pred, combo["radius"], combo["eps"])
                q_raw = q
                q = np.maximum(q, float(args.clip_min))

                q_t = torch.from_numpy(q).view(1, 1, *q.shape)
                accs[name]["image"].update(q_t, tgt)
                accs[name]["pixel"].update(q_t, tgt)

                stats = threshold_metrics(q, gt, score, args.boundary_threshold)
                boundary_stats[name].append(stats)

                if n_boundary:
                    outlier_counts[name][0] += int(
                        (np.abs(q[boundary] - gt[boundary])
                         > args.boundary_outlier_m).sum())
                    outlier_counts[name][1] += n_boundary
                if n_valid:
                    negative_counts[name][0] += int((q_raw[valid] < 0).sum())
                    negative_counts[name][1] += n_valid

            if (image_idx + 1) % 100 == 0:
                print("   {}/{}".format(image_idx + 1, len(dataset)))

    rows = []
    for combo in combos:
        name = combo["name"]
        img = accs[name]["image"].compute()
        pix = accs[name]["pixel"].compute()
        b = pooled_boundary(boundary_stats[name])
        out_n, out_d = outlier_counts[name]
        neg_n, neg_d = negative_counts[name]
        row = {
            "name": name,
            "radius": combo["radius"],
            "eps": combo["eps"],
            "image_rmse": img["rmse"],
            "image_absrel": img["absrel"],
            "image_mae": img["mae"],
            "image_lg10": img["lg10"],
            "image_delta1": img["delta1"],
            "image_delta2": img["delta2"],
            "image_delta3": img["delta3"],
            "pixel_rmse": pix["rmse"],
            "pixel_absrel": pix["absrel"],
            "boundary_outlier_rate": (
                float(out_n) / out_d if out_d else float("nan")),
            "negative_rate": (
                float(neg_n) / neg_d if neg_d else float("nan")),
        }
        row.update(b)
        rows.append(row)

    rows.sort(key=lambda r: r["boundary_rmse"])
    save_csv(out_dir / "guided_filter_sweep.csv", rows)

    baseline = next(r for r in rows if r["name"] == "baseline")
    non_base = [r for r in rows if r["name"] != "baseline"]
    best_boundary = min(non_base, key=lambda r: r["boundary_rmse"])
    best_global = min(non_base, key=lambda r: r["image_rmse"])
    summary = {
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "prediction": args.prediction,
        "num_images": len(dataset),
        "boundary_threshold": args.boundary_threshold,
        "boundary_outlier_m": args.boundary_outlier_m,
        "baseline": baseline,
        "best_by_boundary": best_boundary,
        "best_by_global": best_global,
        "combos": rows,
    }
    save_json(summary, out_dir / "guided_filter_summary.json")

    print("\n=> guided filter sweep（按 boundary RMSE 排序）")
    print("  {:>16s} {:>5s} {:>8s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "name", "r", "eps", "image_rmse", "b_rmse", "f_rmse", "outlier"))
    for r in rows:
        print("  {:>16s} {:>5d} {:>8.4g} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}"
              .format(r["name"], r["radius"], r["eps"], r["image_rmse"],
                      r["boundary_rmse"], r["flat_rmse"],
                      r["boundary_outlier_rate"]))
    print("\n   baseline       image {:.4f} | boundary {:.4f} | flat {:.4f}".format(
        baseline["image_rmse"], baseline["boundary_rmse"], baseline["flat_rmse"]))
    print("   best boundary  {} (image {:.4f}, boundary {:.4f})".format(
        best_boundary["name"], best_boundary["image_rmse"],
        best_boundary["boundary_rmse"]))
    print("   best global    {} (image {:.4f}, boundary {:.4f})".format(
        best_global["name"], best_global["image_rmse"],
        best_global["boundary_rmse"]))
    print("\n=> 结果写入 {}".format(out_dir))


if __name__ == "__main__":
    main()
