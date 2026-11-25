"""逐个验证图诊断：找出把 RMSE/MAE/AbsRel 拉爆的异常图。

用法（服务器上，在仓库根目录）：
    python -m scripts.diagnose_val \
        --checkpoint runs/ablations/ab_paper200_sd0/last.pth.tar --topk 10

    # 再对比 best checkpoint
    python -m scripts.diagnose_val \
        --checkpoint runs/ablations/ab_paper200_sd0/best.pth.tar --topk 10

    # 把每张图的指标写成 CSV
    python -m scripts.diagnose_val --checkpoint ... \
        --csv runs/ablations/ab_paper200_sd0/per_image_val.csv

输出按单图 RMSE 从大到小排列，并显示去掉 top-k 后的平均指标。
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.models.factory import build_model


def load_dataset(cfg, data_root, split):
    return NYUDataset(
        os.path.join(data_root, split), split=split,
        modality=cfg.modality, num_samples=cfg.num_samples,
        max_depth=cfg.max_depth, sparsifier=cfg.sparsifier,
        output_size=cfg.output_size, rgb_normalize=cfg.rgb_normalize,
        lighting_std=cfg.lighting_std,
        translate_px=getattr(cfg, "translate_px", 20),
        color_jitter=getattr(cfg, "color_jitter", 0.4),
        geometric_aug=getattr(cfg, "geometric_aug", True),
        geo_resize_height=getattr(cfg, "geo_resize_height", 250.0),
        geo_rotate_deg=getattr(cfg, "geo_rotate_deg", 5.0),
        resize_interpolation=getattr(cfg, "resize_interpolation", "nearest"),
        depth_resize_interpolation=getattr(
            cfg, "depth_resize_interpolation", "nearest"),
        depth_noise_std=cfg.depth_noise_std,
        val_sampling_seed=cfg.val_sampling_seed,
        augment=False,
    )


def count_input_points(inp, modality):
    if modality == "rgbd":
        depth = inp[3]
    elif modality == "d":
        depth = inp[0]
    else:
        return 0
    return int((depth > 0).sum().item())


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--data-root", default="")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0,
                        help="只检查前 N 张图；0 = 全部")
    parser.add_argument("--print-every", type=int, default=50,
                        help="每 N 张打印一次进度；0 = 不打印")
    parser.add_argument("--csv", default="",
                        help="可选：把所有图片的指标写成 CSV")
    args = parser.parse_args(argv)

    print("loading checkpoint: {}".format(args.checkpoint), flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu",
                      weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    data_root = args.data_root or cfg.data_root
    device = torch.device(args.device)
    print("device: {}".format(device), flush=True)

    dataset = load_dataset(cfg, data_root, args.split)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    total = len(dataset)
    if args.limit > 0:
        total = min(total, args.limit)
    print("dataset: {} 张 {} 图，检查前 {} 张".format(
        len(dataset), args.split, total), flush=True)

    rows = []
    skipped = 0
    started = time.time()
    for index in range(total):
        if args.print_every and (index + 1) % args.print_every == 0:
            elapsed = time.time() - started
            eta = elapsed / (index + 1) * (total - index - 1)
            print("  [{}/{}] elapsed {:.0f}s eta {:.0f}s".format(
                index + 1, total, elapsed, eta), flush=True)
        inp, tgt = dataset[index]
        inp = inp.unsqueeze(0).to(device)
        tgt = tgt.unsqueeze(0).to(device)
        pred = model(inp)

        mask = tgt > 0
        if not bool(mask.any()):
            skipped += 1
            continue

        p = pred[mask]
        t = tgt[mask]
        diff = p - t
        rmse = float((diff ** 2).mean().sqrt().item())
        mae = float(diff.abs().mean().item())
        absrel = float((diff.abs() / t).mean().item())

        p_safe = p.clamp_min(1e-6)
        ratio = torch.maximum(p_safe / t, t / p_safe)
        delta1 = float((ratio < 1.25).float().mean().item())

        valid = int(mask.sum().item())
        height, width = tgt.shape[-2:]
        rows.append({
            "index": index,
            "rmse": rmse,
            "mae": mae,
            "absrel": absrel,
            "delta1": delta1,
            "valid": valid,
            "valid_ratio": valid / float(height * width),
            "input_points": count_input_points(inp[0].cpu(), cfg.modality),
            "target_max": float(t.max().item()),
            "pred_max": float(p.max().item()),
            "pred_min": float(p.min().item()),
            "file": dataset.files[index],
        })

    if not rows:
        print("没有任何有效验证图。")
        return 1

    rows.sort(key=lambda row: row["rmse"], reverse=True)
    rmses = np.array([row["rmse"] for row in rows], dtype=np.float64)

    print("checkpoint : {}".format(Path(args.checkpoint).resolve()))
    print("split      : {} ({} 张有效, {} 张跳过)".format(
        args.split, len(rows), skipped))
    print("mean all   : rmse {:.4f}  absrel {:.4f}  mae {:.4f}  delta1 {:.4f}".format(
        rmses.mean(),
        float(np.mean([row["absrel"] for row in rows])),
        float(np.mean([row["mae"] for row in rows])),
        float(np.mean([row["delta1"] for row in rows])),
    ))
    for k in (1, 3, 5, 10):
        if len(rows) > k:
            print("without top {:>2d}: rmse {:.4f}".format(
                k, float(np.sort(rmses)[:-k].mean())))

    print("\ntop {} by RMSE:".format(args.topk))
    print("rmse      absrel   mae      d1      idx  valid  vr     pts   "
          "tmax    pmax      pmin      file")
    for row in rows[:args.topk]:
        print("{rmse:9.3f} {absrel:8.3f} {mae:8.3f} {delta1:6.3f} "
              "{index:5d} {valid:6d} {valid_ratio:5.3f} {input_points:5d} "
              "{target_max:7.2f} {pred_max:9.2f} {pred_min:9.2f} {file}".format(
                  **row))

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["index", "rmse", "mae", "absrel", "delta1", "valid",
                  "valid_ratio", "input_points", "target_max",
                  "pred_max", "pred_min", "file"]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print("\nCSV: {}".format(csv_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
