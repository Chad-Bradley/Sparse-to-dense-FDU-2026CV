"""E2：从最终 checkpoint 出发，用边界加权 MSE + 梯度辅助损失微调。

用法：

    python -m scripts.finetune_boundary \
        --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar \
        --epochs 3 --lr 1e-4 \
        --edge-weight 1.0 --gradient-weight 0.1 \
        --run-name ab_edge_ft_e1_g01_sd0

损失：

    L = Σ w·(pred-GT)² / Σ w + λ_g · GradientLoss
    w = 1 + λ_e · 1[Sobel(GT) >= threshold]

每个 epoch 同时记录全局指标和 boundary/flat 指标，便于看边界是否真的改善。
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from s2d.analysis import gradient_magnitude, threshold_metrics
from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.engine import train_one_epoch
from s2d.losses import MaskedBoundaryLoss, MaskedRobustBoundaryLoss
from s2d.metrics import MetricAccumulator
from s2d.models.factory import build_model
from s2d.utils import collect_run_info, save_json

CSV_FIELDS = [
    "epoch", "lr", "epoch_seconds", "train_loss", "train_rmse",
    "train_absrel", "val_rmse", "val_absrel", "val_mae", "val_lg10",
    "val_delta1", "val_delta2", "val_delta3",
    "boundary_rmse", "boundary_absrel", "boundary_mae",
    "flat_rmse", "boundary_ratio", "boundary_outlier_rate",
]


def parse_args():
    p = argparse.ArgumentParser(description="E2 边界损失微调")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--out-dir", default=str(Config().out_dir))
    p.add_argument("--run-name", default="")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--edge-weight", type=float, default=1.0)
    p.add_argument("--gradient-weight", type=float, default=0.1)
    p.add_argument("--edge-threshold", type=float, default=0.5)
    p.add_argument("--robust-mode", default="none",
                   choices=["none", "berhu", "topk"],
                   help="none=原 E2 边界加权；berhu/topk 走 robust 分支")
    p.add_argument("--robust-weight", type=float, default=1.0)
    p.add_argument("--robust-c", type=float, default=0.5,
                   help="BerHu 的 c（米）")
    p.add_argument("--robust-topk", type=float, default=0.05,
                   help="top-k 比例，默认 5%%")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unique_run_dir(out_dir, name):
    base = Path(out_dir)
    path = base / name
    idx = 1
    while path.exists():
        path = base / "{}_{}".format(name, idx)
        idx += 1
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_loaders(cfg, args):
    common = dict(
        modality=cfg.modality,
        num_samples=cfg.num_samples,
        max_depth=cfg.max_depth,
        sparsifier=cfg.sparsifier,
        output_size=cfg.output_size,
        rgb_normalize=cfg.rgb_normalize,
        lighting_std=cfg.lighting_std,
        translate_px=cfg.translate_px,
        color_jitter=cfg.color_jitter,
        geometric_aug=cfg.geometric_aug,
        geo_resize_height=cfg.geo_resize_height,
        geo_rotate_deg=cfg.geo_rotate_deg,
        resize_interpolation=cfg.resize_interpolation,
        depth_resize_interpolation=cfg.depth_resize_interpolation,
        depth_noise_std=cfg.depth_noise_std,
        val_sampling_seed=cfg.val_sampling_seed,
    )
    train_ds = NYUDataset(os.path.join(cfg.data_root, "train"),
                          split="train", **common)
    val_ds = NYUDataset(os.path.join(cfg.data_root, "val"),
                        split="val", **common)
    if args.limit_train:
        train_ds = Subset(train_ds, range(min(args.limit_train, len(train_ds))))
    if args.limit_val:
        val_ds = Subset(val_ds, range(min(args.limit_val, len(val_ds))))

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True,
        drop_last=False, generator=generator)
    val_loader = DataLoader(
        val_ds, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)
    return train_loader, val_loader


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
    }


@torch.no_grad()
def evaluate_with_boundary(model, loader, device, threshold):
    model.eval()
    img_acc = MetricAccumulator("image")
    pix_acc = MetricAccumulator("pixel")
    stats = []
    outlier_n = 0
    outlier_d = 0

    for inp, tgt in loader:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        pred = model(inp)
        img_acc.update(pred, tgt)
        pix_acc.update(pred, tgt)

        pr = pred[0, 0].cpu().numpy()
        gt = tgt[0, 0].cpu().numpy()
        score = gradient_magnitude(gt)
        stats.append(threshold_metrics(pr, gt, score, threshold))

        valid = gt > 0
        boundary = valid & (score >= float(threshold))
        if boundary.any():
            outlier_n += int((np.abs(pr[boundary] - gt[boundary]) > 0.1).sum())
            outlier_d += int(boundary.sum())

    b = pooled_boundary(stats)
    b["boundary_outlier_rate"] = (
        float(outlier_n) / outlier_d if outlier_d else float("nan"))
    return {"image": img_acc.compute(), "pixel": pix_acc.compute(),
            "boundary": b}


def save_checkpoint(path, model, optimizer, epoch, best_rmse, cfg,
                    boundary_loss):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_rmse": best_rmse,
        "config": cfg.to_dict(),
        "stage": "boundary_finetune",
        "boundary_loss": boundary_loss,
    }, path)


def append_csv(path, row):
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    seed_everything(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    if args.data_root:
        cfg.data_root = args.data_root
    cfg.epochs = args.epochs
    cfg.lr = args.lr
    cfg.batch_size = args.batch_size
    cfg.eval_batch_size = args.eval_batch_size
    cfg.seed = args.seed
    cfg.criterion = "boundary"
    cfg.loss_edge_weight = args.edge_weight
    cfg.loss_gradient_weight = args.gradient_weight
    cfg.loss_edge_threshold = args.edge_threshold
    cfg.clip_grad_norm = args.clip_grad_norm
    cfg.workers = args.workers
    cfg.out_dir = args.out_dir

    if args.run_name:
        name = args.run_name
    elif args.robust_mode != "none":
        name = "ab_edge_ft_robust_{}_w{:g}_sd{}".format(
            args.robust_mode, args.robust_weight, args.seed)
    else:
        name = "ab_edge_ft_e{:g}_g{:g}_sd{}".format(
            args.edge_weight, args.gradient_weight, args.seed)
    run_dir = unique_run_dir(args.out_dir, name)
    cfg.run_name = run_dir.name
    save_json(cfg.to_dict(), run_dir / "config.json")
    loss_cfg = {
        "edge_weight": args.edge_weight,
        "gradient_weight": args.gradient_weight,
        "edge_threshold": args.edge_threshold,
        "robust_mode": args.robust_mode,
        "robust_weight": args.robust_weight,
        "robust_c": args.robust_c,
        "robust_topk": args.robust_topk,
        "base_checkpoint": args.checkpoint,
    }
    save_json(loss_cfg, run_dir / "boundary_loss.json")
    run_info = collect_run_info({"boundary_loss": loss_cfg})
    save_json(run_info, run_dir / "run_info.json")
    summary = {
        "run_name": run_dir.name,
        "status": "running",
        "started_at": run_info["timestamp"],
        "base_checkpoint": args.checkpoint,
        "epochs_planned": cfg.epochs,
        "boundary_loss": loss_cfg,
        "best_rmse": None,
        "best_epoch": None,
        "best_boundary_rmse": None,
        "best_boundary_epoch": None,
    }
    save_json(summary, run_dir / "summary.json")

    train_loader, val_loader = build_loaders(cfg, args)
    device = torch.device(args.device)
    model = build_model(cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["model"])
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, nesterov=False)
    if args.robust_mode == "none":
        criterion = MaskedBoundaryLoss(
            edge_weight=args.edge_weight,
            gradient_weight=args.gradient_weight,
            edge_threshold=args.edge_threshold)
    else:
        criterion = MaskedRobustBoundaryLoss(
            robust_mode=args.robust_mode,
            robust_weight=args.robust_weight,
            edge_threshold=args.edge_threshold,
            berhu_c=args.robust_c,
            topk_fraction=args.robust_topk)

    print("=> base checkpoint: {}".format(args.checkpoint))
    print("   run: {}".format(run_dir))
    print("   loss: edge_weight={} gradient_weight={} threshold={} "
          "robust={}/{}".format(
              args.edge_weight, args.gradient_weight, args.edge_threshold,
              args.robust_mode, args.robust_weight))
    print("   train {} | val {}".format(len(train_loader.dataset),
                                        len(val_loader.dataset)))

    best_rmse = float("inf")
    best_boundary = float("inf")
    best_epoch = None
    best_boundary_epoch = None
    started = time.time()

    try:
        for epoch in range(cfg.epochs):
            t0 = time.time()
            train_m = train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                epoch=epoch, print_freq=args.print_freq,
                reduction="image", clip_grad_norm=args.clip_grad_norm)
            val = evaluate_with_boundary(
                model, val_loader, device, args.edge_threshold)
            img = val["image"]
            b = val["boundary"]
            elapsed = time.time() - t0

            row = {
                "epoch": epoch + 1,
                "lr": args.lr,
                "epoch_seconds": elapsed,
                "train_loss": train_m["loss"],
                "train_rmse": train_m["rmse"],
                "train_absrel": train_m["absrel"],
                "val_rmse": img["rmse"],
                "val_absrel": img["absrel"],
                "val_mae": img["mae"],
                "val_lg10": img["lg10"],
                "val_delta1": img["delta1"],
                "val_delta2": img["delta2"],
                "val_delta3": img["delta3"],
                "boundary_rmse": b["boundary_rmse"],
                "boundary_absrel": b["boundary_absrel"],
                "boundary_mae": b["boundary_mae"],
                "flat_rmse": b["flat_rmse"],
                "boundary_ratio": b["boundary_ratio"],
                "boundary_outlier_rate": b["boundary_outlier_rate"],
            }
            append_csv(run_dir / "metrics.csv", row)

            save_checkpoint(run_dir / "last.pth.tar", model, optimizer,
                            epoch, best_rmse, cfg, loss_cfg)
            if img["rmse"] < best_rmse:
                best_rmse = img["rmse"]
                best_epoch = epoch + 1
                save_checkpoint(run_dir / "best.pth.tar", model, optimizer,
                                epoch, best_rmse, cfg, loss_cfg)
            if b["boundary_rmse"] < best_boundary:
                best_boundary = b["boundary_rmse"]
                best_boundary_epoch = epoch + 1
                save_checkpoint(run_dir / "best_boundary.pth.tar",
                                model, optimizer, epoch, best_rmse,
                                cfg, loss_cfg)

            summary.update({
                "best_rmse": best_rmse,
                "best_epoch": best_epoch,
                "best_boundary_rmse": best_boundary,
                "best_boundary_epoch": best_boundary_epoch,
                "last_metrics": row,
            })
            save_json(summary, run_dir / "summary.json")

            print("\n=> epoch {}/{}  {:.1f}s".format(
                epoch + 1, cfg.epochs, elapsed))
            print("   image    rmse {:.4f}  absrel {:.4f}  d1 {:.4f}".format(
                img["rmse"], img["absrel"], img["delta1"]))
            print("   boundary rmse {:.4f}  absrel {:.4f}  ratio {:.4f}".format(
                b["boundary_rmse"], b["boundary_absrel"],
                b["boundary_ratio"]))
            print("   flat     rmse {:.4f}".format(b["flat_rmse"]))

        summary["status"] = "completed"
        summary["total_seconds"] = time.time() - started
        save_json(summary, run_dir / "summary.json")
        print("\n=> 完成: {}  best image {:.4f} (epoch {}), "
              "best boundary {:.4f} (epoch {})".format(
                  run_dir, best_rmse, best_epoch,
                  best_boundary, best_boundary_epoch))
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = repr(exc)
        summary["total_seconds"] = time.time() - started
        save_json(summary, run_dir / "summary.json")
        raise


if __name__ == "__main__":
    main()
