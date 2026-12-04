"""E3a：边缘感知全分辨率残差头微调。

从现有 checkpoint 出发，给 SparseToDense 加一个 zero-init 的
EdgeAwareResidualHead；前 N 个 epoch 只训 head（backbone eval），
之后联合低 lr 微调。

用法：

    python -m scripts.finetune_edge \
        --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar \
        --epochs 3 --head-only-epochs 1 --lr 1e-4 \
        --run-name ab_edge_head_e3a_sd0

控制组：

    python -m scripts.finetune_edge \
        --checkpoint ... --no-edge-residual \
        --epochs 3 --lr 1e-4 --run-name ab_edge_ft_control_e3_sd0
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.engine import train_one_epoch
from s2d.losses import MaskedMSELoss
from s2d.models.factory import build_model
from s2d.utils import collect_run_info, save_json

from scripts.finetune_boundary import (
    CSV_FIELDS,
    append_csv,
    build_loaders,
    evaluate_with_boundary,
    unique_run_dir,
)


def parse_args():
    p = argparse.ArgumentParser(description="E3a edge residual head fine-tune")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="")
    p.add_argument("--out-dir", default=str(Config().out_dir))
    p.add_argument("--run-name", default="")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--head-only-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--edge-residual-hidden", type=int, default=16)
    p.add_argument("--no-edge-residual", action="store_true",
                   help="控制组：不建 edge head")
    p.add_argument("--high-res-head", action="store_true",
                   help="E3b：decoder 后加一级 UpProj（256×320）")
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


def save_checkpoint(path, model, optimizer, epoch, best_rmse, cfg):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_rmse": best_rmse,
        "config": cfg.to_dict(),
        "stage": "edge_head_finetune",
    }, path)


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
    cfg.criterion = "mse"
    cfg.clip_grad_norm = args.clip_grad_norm
    cfg.workers = args.workers
    cfg.out_dir = args.out_dir
    cfg.edge_residual = bool(not args.no_edge_residual and not args.high_res_head)
    cfg.edge_residual_hidden = args.edge_residual_hidden
    cfg.high_res_head = bool(args.high_res_head)

    name = args.run_name or (
        "ab_edge_highres_e3b_sd{}".format(args.seed)
        if args.high_res_head else
        ("ab_edge_ft_control_e3_sd{}".format(args.seed)
         if args.no_edge_residual else
         "ab_edge_head_e3a_sd{}".format(args.seed)))
    run_dir = unique_run_dir(args.out_dir, name)
    cfg.run_name = run_dir.name
    save_json(cfg.to_dict(), run_dir / "config.json")
    run_info = collect_run_info({
        "base_checkpoint": args.checkpoint,
        "edge_residual": cfg.edge_residual,
        "head_only_epochs": args.head_only_epochs,
    })
    save_json(run_info, run_dir / "run_info.json")
    summary = {
        "run_name": run_dir.name,
        "status": "running",
        "started_at": run_info["timestamp"],
        "base_checkpoint": args.checkpoint,
        "epochs_planned": cfg.epochs,
        "edge_residual": cfg.edge_residual,
        "edge_residual_hidden": cfg.edge_residual_hidden,
        "high_res_head": cfg.high_res_head,
        "head_only_epochs": args.head_only_epochs,
        "best_rmse": None,
        "best_epoch": None,
        "best_boundary_rmse": None,
        "best_boundary_epoch": None,
    }
    save_json(summary, run_dir / "summary.json")

    train_loader, val_loader = build_loaders(cfg, args)
    device = torch.device(args.device)
    model = build_model(cfg, pretrained=False).to(device)

    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if args.high_res_head:
        new_prefixes = ("extra_up.", "conv3_hr.")
    elif not args.no_edge_residual:
        new_prefixes = ("edge_head.",)
    else:
        new_prefixes = ()
    bad_missing = [
        k for k in missing
        if not any(k.startswith(prefix) for prefix in new_prefixes)
    ]
    if unexpected or bad_missing:
        raise RuntimeError(
            "checkpoint mismatch: unexpected={}, missing={}".format(
                unexpected, bad_missing))

    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, nesterov=False)
    criterion = MaskedMSELoss()

    print("=> base checkpoint: {}".format(args.checkpoint))
    print("   run: {}".format(run_dir))
    print("   edge_residual={} high_res_head={} hidden={} head_only_epochs={}".format(
        cfg.edge_residual, cfg.high_res_head,
        cfg.edge_residual_hidden, args.head_only_epochs))
    print("   train {} | val {}".format(len(train_loader.dataset),
                                        len(val_loader.dataset)))

    best_rmse = float("inf")
    best_boundary = float("inf")
    best_epoch = None
    best_boundary_epoch = None
    started = time.time()

    try:
        for epoch in range(cfg.epochs):
            head_only = ((cfg.edge_residual or cfg.high_res_head)
                         and epoch < args.head_only_epochs)
            if cfg.high_res_head:
                new_prefixes = ("extra_up.", "conv3_hr.")
            else:
                new_prefixes = ("edge_head.",)
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(
                    not head_only or name.startswith(new_prefixes))

            t0 = time.time()
            train_m = train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                epoch=epoch, print_freq=args.print_freq,
                reduction="image", clip_grad_norm=args.clip_grad_norm,
                model_train_mode=not head_only)
            val = evaluate_with_boundary(
                model, val_loader, device, threshold=0.5)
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
                            epoch, best_rmse, cfg)
            if img["rmse"] < best_rmse:
                best_rmse = img["rmse"]
                best_epoch = epoch + 1
                save_checkpoint(run_dir / "best.pth.tar", model, optimizer,
                                epoch, best_rmse, cfg)
            if b["boundary_rmse"] < best_boundary:
                best_boundary = b["boundary_rmse"]
                best_boundary_epoch = epoch + 1
                save_checkpoint(run_dir / "best_boundary.pth.tar",
                                model, optimizer, epoch, best_rmse, cfg)

            summary.update({
                "best_rmse": best_rmse,
                "best_epoch": best_epoch,
                "best_boundary_rmse": best_boundary,
                "best_boundary_epoch": best_boundary_epoch,
                "last_metrics": row,
            })
            save_json(summary, run_dir / "summary.json")

            print("\n=> epoch {}/{}  {:.1f}s  head_only={}".format(
                epoch + 1, cfg.epochs, elapsed, head_only))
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
