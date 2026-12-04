"""边界 / 无纹理区域分析入口。

运行（从 s2d_baseline/ 目录）：

    python -m scripts.analyze --checkpoint runs/<run>/best.pth.tar
    python -m scripts.analyze --checkpoint ... --bins 5 --stride 4

输出：
    终端两张表 + <checkpoint 目录>/analysis/<split>/<checkpoint名>/
        boundary.csv   按 GT 深度梯度分桶
        texture.csv    按 RGB 局部方差分桶

解读：
    boundary 桶从低到高 = 从平坦区域到物体轮廓；
    texture  桶从低到高 = 从无纹理区域（白墙/桌面）到纹理丰富区域。
    如果最后几桶的 RMSE 明显更高，就说明模型在边界处更差。
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from s2d.analysis import (
    gradient_magnitude,
    local_variance,
    rgb_to_gray,
    summarize_bins,
    threshold_metrics,
)
from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from s2d.models.factory import build_model
from s2d.utils import save_json

IN_CHANNELS = {"rgb": 3, "d": 1, "rgbd": 4}


def parse_args():
    p = argparse.ArgumentParser(description="边界 / 无纹理分桶分析")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="val", choices=["train", "val"])
    p.add_argument("--data-root", default="")
    p.add_argument("--output-dir", default="",
                   help="默认 <checkpoint 目录>/analysis/<split>/<checkpoint名>")
    p.add_argument("--bins", type=int, default=4)
    p.add_argument("--stride", type=int, default=8,
                   help="每 N 个有效像素取 1 个，控制分桶分析内存；1 = 全量")
    p.add_argument("--boundary-threshold", type=float, default=0.05,
                   help="GT Sobel 梯度阈值；默认 0.05，>= 该值算边界")
    p.add_argument("--boundary-thresholds", default="0.01,0.02,0.05,0.1,0.2",
                   help="逗号分隔的阈值扫描；默认值会自动包含 --boundary-threshold")
    p.add_argument("--error-percentiles", default="50,90,95,99,99.9",
                   help="边界绝对误差分位数")
    p.add_argument("--error-topk", default="0.001,0.005,0.01,0.05",
                   help="top-k 误差对平方误差和的贡献比例，逗号分隔")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def print_table(name, rows):
    print("\n[{}]".format(name))
    print("  {:>3s}  {:>10s}  {:>10s}  {:>9s}  {:>8s}  {:>8s}".format(
        "bin", "lo", "hi", "pixels", "rmse", "absrel"))
    for r in rows:
        print("  {:>3d}  {:>10.4f}  {:>10.4f}  {:>9d}  {:>8.4f}  {:>8.4f}"
              .format(r["bin"], r["lo"], r["hi"], r["n"],
                      r["rmse"], r["absrel"]))


def save_csv(path, rows, fieldnames=None):
    fieldnames = fieldnames or ["bin", "lo", "hi", "n", "rmse", "absrel"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_thresholds(text, required):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    values.append(float(required))
    return sorted(set(values))


def _finite(values):
    return [v for v in values if np.isfinite(v)]


def _abs_error_summary(errors, percentiles, topk_fractions):
    """边界绝对误差的分布 + 尾部贡献。"""
    err = np.asarray(errors, dtype=np.float64)
    if err.size == 0:
        return {"n": 0}
    sq = err * err
    total = float(sq.sum())
    order = np.argsort(sq)[::-1]
    sorted_sq = sq[order]
    cum = np.cumsum(sorted_sq)
    topk = {}
    for frac in topk_fractions:
        k = max(1, int(round(err.size * frac)))
        k = min(k, err.size)
        topk["top_{:g}pct".format(100.0 * frac)] = (
            float(cum[k - 1] / total) if total > 0 else float("nan"))
    q = {}
    for p in percentiles:
        q["p{:g}".format(p)] = float(np.percentile(err, p))
    return {
        "n": int(err.size),
        "mean_abs": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(sq))),
        "max_abs": float(err.max()),
        "quantiles_abs": q,
        "topk_squared_error_share": topk,
        "fraction_abs_gt": {
            "0.05m": float(np.mean(err > 0.05)),
            "0.1m": float(np.mean(err > 0.1)),
            "0.2m": float(np.mean(err > 0.2)),
            "0.5m": float(np.mean(err > 0.5)),
        },
    }


def pooled_threshold_row(stats, threshold):
    """把逐图 threshold_metrics 汇总成 pooled 指标。"""
    n_valid = sum(s["n_valid"] for s in stats)
    n_boundary = sum(s["n_boundary"] for s in stats)
    n_flat = sum(s["n_flat"] for s in stats)

    def _pooled(key, n_key):
        n = sum(s[n_key] for s in stats)
        if n == 0:
            return float("nan")
        if key.endswith("_rmse"):
            # 由每图 RMSE 还原平方误差和
            total = sum(
                (s[key] ** 2) * s[n_key]
                for s in stats if np.isfinite(s[key])
            )
            return float(np.sqrt(total / n))
        if key.endswith("_absrel") or key.endswith("_mae"):
            total = sum(
                s[key] * s[n_key]
                for s in stats if np.isfinite(s[key])
            )
            return float(total / n)
        raise ValueError("unknown metric: {}".format(key))

    boundary_rmse = [s["boundary_rmse"] for s in stats]
    flat_rmse = [s["flat_rmse"] for s in stats]
    boundary_rmse = _finite(boundary_rmse)
    flat_rmse = _finite(flat_rmse)

    row = {
        "threshold": float(threshold),
        "n_valid": n_valid,
        "n_boundary": n_boundary,
        "n_flat": n_flat,
        "boundary_ratio": (
            float(n_boundary) / n_valid if n_valid else float("nan")),
        "global_rmse": _pooled("global_rmse", "n_valid"),
        "global_absrel": _pooled("global_absrel", "n_valid"),
        "global_mae": _pooled("global_mae", "n_valid"),
        "boundary_rmse": _pooled("boundary_rmse", "n_boundary"),
        "boundary_absrel": _pooled("boundary_absrel", "n_boundary"),
        "boundary_mae": _pooled("boundary_mae", "n_boundary"),
        "flat_rmse": _pooled("flat_rmse", "n_flat"),
        "flat_absrel": _pooled("flat_absrel", "n_flat"),
        "flat_mae": _pooled("flat_mae", "n_flat"),
        "image_boundary_rmse_mean": (
            float(np.mean(boundary_rmse)) if boundary_rmse else float("nan")),
        "image_boundary_rmse_std": (
            float(np.std(boundary_rmse, ddof=1))
            if len(boundary_rmse) > 1 else float("nan")),
        "image_flat_rmse_mean": (
            float(np.mean(flat_rmse)) if flat_rmse else float("nan")),
        "image_flat_rmse_std": (
            float(np.std(flat_rmse, ddof=1))
            if len(flat_rmse) > 1 else float("nan")),
    }
    return row


def print_threshold_table(rows):
    print("\n[boundary threshold sweep]")
    print("  {:>8s}  {:>9s}  {:>10s}  {:>10s}  {:>10s}  {:>10s}".format(
        "thr", "b_ratio", "b_rmse", "f_rmse", "b_absrel", "f_absrel"))
    for r in rows:
        print("  {:>8.4f}  {:>9.4f}  {:>10.4f}  {:>10.4f}  {:>10.4f}  {:>10.4f}"
              .format(r["threshold"], r["boundary_ratio"],
                      r["boundary_rmse"], r["flat_rmse"],
                      r["boundary_absrel"], r["flat_absrel"]))


def main():
    args = parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    data_root = args.data_root or cfg.data_root
    ckpt_path = Path(args.checkpoint).resolve()
    out_dir = (Path(args.output_dir) if args.output_dir
               else ckpt_path.parent / "analysis" / args.split / ckpt_path.stem)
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
        # 分析必须是确定性的：即使 --split train 也不要随机增广/光照噪声
        augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print("=> checkpoint: {}".format(args.checkpoint))
    print("   {} 张 {} 图 | bins={} stride={}".format(
        len(dataset), args.split, args.bins, args.stride))

    thresholds = parse_thresholds(args.boundary_thresholds,
                                  args.boundary_threshold)
    percentiles = [float(x.strip()) for x in
                   str(args.error_percentiles).split(",") if x.strip()]
    topk = [float(x.strip()) for x in
            str(args.error_topk).split(",") if x.strip()]
    per_image = {t: [] for t in thresholds}
    boundary_abs_errors = []

    boundary_scores, texture_scores = [], []
    sq_errs, abs_rel_errs = [], []

    with torch.no_grad():
        for image_idx, (inp, tgt) in enumerate(loader):
            inp = inp.to(device, non_blocking=True)
            pred = model(inp)
            pred = pred[0, 0].cpu().numpy()
            gt = tgt[0, 0].cpu().numpy()

            mask = gt > 0
            flat = np.flatnonzero(mask)
            if args.stride > 1:
                flat = flat[::args.stride]

            diff = pred - gt
            sq_errs.append((diff[mask] ** 2)[::args.stride])
            abs_rel_errs.append((np.abs(diff[mask]) / gt[mask])[::args.stride])
            score = gradient_magnitude(gt)
            boundary_scores.append(score[mask][::args.stride])

            # 默认阈值下的边界绝对误差，用于误差分布 / top-k 尾部分析。
            default_boundary = mask & (score >= float(args.boundary_threshold))
            if default_boundary.any():
                boundary_abs_errors.append(
                    np.abs(pred[default_boundary] - gt[default_boundary]))

            # 逐图、逐阈值统计边界/平坦区域；不抽样边界像素。
            for threshold in thresholds:
                stats = threshold_metrics(pred, gt, score, threshold)
                stats["image"] = image_idx
                per_image[threshold].append(stats)

            if cfg.modality != "d":
                rgb = inp[0, :3].permute(1, 2, 0).cpu().numpy()
                if cfg.rgb_normalize:
                    # 还原到 [0,1] 再算局部方差，否则每通道的 std 会改变纹理尺度
                    rgb = rgb * IMAGENET_STD + IMAGENET_MEAN
                texture_scores.append(
                    local_variance(rgb_to_gray(rgb))[mask][::args.stride])

    sq = np.concatenate(sq_errs)
    rel = np.concatenate(abs_rel_errs)
    n_pix = sq.size
    print("\n=> 全局（抽样后，pixel-wise）: RMSE {:.4f}  AbsRel {:.4f}  像素 {}"
          .format(float(np.sqrt(sq.mean())), float(rel.mean()), n_pix))

    boundary = np.concatenate(boundary_scores)
    rows, _ = summarize_bins(boundary, sq, rel, bins=args.bins)
    print_table("boundary（GT 深度梯度，越大越靠近物体轮廓）", rows)
    save_csv(out_dir / "boundary.csv", rows)

    if texture_scores:
        texture = np.concatenate(texture_scores)
        rows, _ = summarize_bins(texture, sq, rel, bins=args.bins)
        print_table("texture（RGB 局部方差，越小越无纹理）", rows)
        save_csv(out_dir / "texture.csv", rows)
    else:
        print("\n[texture] 跳过：modality=d 时没有 RGB，无法计算纹理")

    # 固定阈值：边界 vs 平坦区域的像素级指标
    threshold_rows = [
        pooled_threshold_row(per_image[t], t) for t in thresholds
    ]
    threshold_fields = [
        "threshold", "n_valid", "n_boundary", "n_flat", "boundary_ratio",
        "global_rmse", "global_absrel", "global_mae",
        "boundary_rmse", "boundary_absrel", "boundary_mae",
        "flat_rmse", "flat_absrel", "flat_mae",
        "image_boundary_rmse_mean", "image_boundary_rmse_std",
        "image_flat_rmse_mean", "image_flat_rmse_std",
    ]
    print_threshold_table(threshold_rows)
    save_csv(out_dir / "boundary_thresholds.csv", threshold_rows,
             fieldnames=threshold_fields)

    default_stats = per_image[args.boundary_threshold]
    per_image_fields = [
        "image", "threshold", "n_valid", "n_boundary", "n_flat",
        "boundary_ratio", "global_rmse", "global_absrel", "global_mae",
        "boundary_rmse", "boundary_absrel", "boundary_mae",
        "flat_rmse", "flat_absrel", "flat_mae",
    ]
    save_csv(out_dir / "boundary_per_image.csv", default_stats,
             fieldnames=per_image_fields)

    default_row = next(
        r for r in threshold_rows
        if r["threshold"] == float(args.boundary_threshold))
    summary = {
        "boundary_threshold": float(args.boundary_threshold),
        "thresholds": [float(t) for t in thresholds],
        "pooled": default_row,
        "per_image_csv": str(out_dir / "boundary_per_image.csv"),
    }
    save_json(summary, out_dir / "boundary_summary.json")

    error_dist = _abs_error_summary(
        np.concatenate(boundary_abs_errors) if boundary_abs_errors else [],
        percentiles, topk)
    error_dist.update({
        "boundary_threshold": float(args.boundary_threshold),
        "percentiles": percentiles,
        "topk_fractions": topk,
    })
    save_json(error_dist, out_dir / "boundary_error_distribution.json")

    print("\n=> 边界绝对误差分布（threshold={:.4f}）".format(
        args.boundary_threshold))
    if error_dist.get("n", 0) == 0:
        print("   没有边界像素")
    else:
        print("   n={}  mean={:.4f}  RMSE={:.4f}  max={:.4f}".format(
            error_dist["n"], error_dist["mean_abs"],
            error_dist["rmse"], error_dist["max_abs"]))
        print("   分位数: {}".format(
            "  ".join("{}={:.4f}".format(k, v)
                      for k, v in error_dist["quantiles_abs"].items())))
        print("   top-k 平方误差贡献: {}".format(
            "  ".join("{}={:.1%}".format(k, v)
                      for k, v in error_dist["topk_squared_error_share"].items())))

    print("\n=> 默认 boundary threshold = {:.4f}（GT Sobel 梯度）".format(
        args.boundary_threshold))
    print("   边界像素 {} / 有效像素 {}（{:.2f}%）".format(
        int(default_row["n_boundary"]), int(default_row["n_valid"]),
        100.0 * default_row["boundary_ratio"]))
    print("   global   RMSE {:.4f}  AbsRel {:.4f}".format(
        default_row["global_rmse"], default_row["global_absrel"]))
    print("   boundary RMSE {:.4f}  AbsRel {:.4f}".format(
        default_row["boundary_rmse"], default_row["boundary_absrel"]))
    print("   flat     RMSE {:.4f}  AbsRel {:.4f}".format(
        default_row["flat_rmse"], default_row["flat_absrel"]))
    print("   boundary/flat RMSE = {:.2f}x".format(
        default_row["boundary_rmse"] / default_row["flat_rmse"]))
    print("   per-image boundary RMSE: {:.4f} ± {:.4f}".format(
        default_row["image_boundary_rmse_mean"],
        default_row["image_boundary_rmse_std"]))

    print("\n=> 结果写入 {}".format(out_dir))


if __name__ == "__main__":
    main()
