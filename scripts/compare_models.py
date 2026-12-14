"""Batch-2 qualitative figures: same samples, several checkpoints (V10-V13).

Run this **on the server** (it needs the NYU h5 data and the ``.pth.tar``
checkpoints).  The script renders:

    V10  RGB | SPARSE | GT | every model's prediction, plus |err| below
    V11  signed error (pred - GT) for one reference model
    V12  pre-module / post-module / residual for a refiner or edge-head model
    V13  |err| vs distance to the nearest GT boundary, plus boundary overlays

The sparse observations are deterministic per validation index
(``val_sampling_seed + index`` in ``NYUDataset``), so all checkpoints must agree
on ``modality / num_samples / sparsifier / max_depth / output_size /
rgb_normalize / val_sampling_seed``.  The script checks this and aborts on a
mismatch; otherwise the comparison would mix different inputs.

Example
-------
On the training server the results live under ``runs_big/ablations``; the
local mirror uses ``runs/results``.

    R=runs_big/ablations
    python -m scripts.compare_models \
      --checkpoint baseline="$R/ab_base_sd0/best.pth.tar" \
      --checkpoint ac="$R/ab_final_none_skip_sd0/best.pth.tar" \
      --checkpoint abc_lr01="$R/ab_final_none_sparse_skip_sd0/best.pth.tar" \
      --checkpoint final_lr02="$R/ab_sens_lr02_sd1/best.pth.tar" \
      --indices-from "$R/ab_sens_lr02_sd1/per_image_best.csv" \
      --top 3 --median 1 --best 1 \
      --figures v10 v11 --output-dir figures/qualitative

The report's six-panel grid (baseline 0.01 / 0.02, none, sparse, skip, final .02)
is wired in ``scripts/run_compare_models.sh``; it passes ``--v10-layout grid``.

Add ``--figures v12 v13`` later; V12 auto-selects a checkpoint whose config has
``refiner != none`` or ``edge_residual``, or pass ``--residual-model NAME``
where NAME is one of the ``--checkpoint`` names.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from s2d.config import Config
from s2d.data.dataset import NYUDataset
from s2d.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from s2d.models.factory import build_model
from scripts._compare_plot import (
    render_all_models_grid,
    render_boundary_overlay,
    render_edge_distance,
    render_residual_grid,
    render_sample_comparison,
    render_sample_grid,
    render_signed_grid,
)
from scripts._plot_style import REPO_ROOT

SHARED_CONFIG_KEYS = [
    "modality", "num_samples", "max_depth", "sparsifier", "output_size",
    "rgb_normalize", "val_sampling_seed", "resize_interpolation",
    "depth_resize_interpolation",
]


# ---------------------------------------------------------------------------
# checkpoint / data loading
# ---------------------------------------------------------------------------

def parse_checkpoints(items):
    paths = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                "--checkpoint must be NAME=PATH, got {!r}".format(item))
        name, path = item.split("=", 1)
        name = name.strip()
        if not name or not path.strip():
            raise argparse.ArgumentTypeError(
                "--checkpoint must be NAME=PATH, got {!r}".format(item))
        if name in paths:
            raise argparse.ArgumentTypeError(
                "duplicate checkpoint name {!r}".format(name))
        paths[name] = Path(path.strip())
    return paths


def _load_checkpoint(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(str(path), map_location="cpu")


def read_configs(paths):
    configs = {}
    print("Reading checkpoint configs ...", flush=True)
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError("checkpoint not found: {}".format(path))
        print("  loading config: {:<14s} {}".format(name, path), flush=True)
        ckpt = _load_checkpoint(path)
        if "config" not in ckpt:
            raise KeyError("{} has no 'config' entry".format(path))
        configs[name] = Config.from_dict(ckpt["config"])
        del ckpt
    print("Configs loaded.", flush=True)
    return configs


def validate_shared_config(configs):
    ref_name = next(iter(configs))
    ref = configs[ref_name]
    mismatches = []
    for key in SHARED_CONFIG_KEYS:
        values = {name: getattr(cfg, key) for name, cfg in configs.items()}
        normalized = {name: tuple(v) if isinstance(v, list) else v
                      for name, v in values.items()}
        if len(set(map(repr, normalized.values()))) > 1:
            mismatches.append((key, values))
    if mismatches:
        lines = ["The checkpoints do not share the same evaluation input:"]
        for key, values in mismatches:
            lines.append("  {}:".format(key))
            for name, value in values.items():
                lines.append("    {:<14s} {}".format(name, value))
        lines.append("Use checkpoints from the same sampling protocol, or "
                     "re-evaluate the odd ones with matching flags.")
        raise SystemExit("\n".join(lines))
    return ref


def build_dataset(ref_cfg, data_root, split):
    root = data_root or ref_cfg.data_root
    root = os.path.join(root, split)
    print("Scanning dataset: {}".format(root), flush=True)
    dataset = NYUDataset(
        root, split=split, modality=ref_cfg.modality,
        num_samples=ref_cfg.num_samples, max_depth=ref_cfg.max_depth,
        sparsifier=ref_cfg.sparsifier, output_size=ref_cfg.output_size,
        rgb_normalize=ref_cfg.rgb_normalize, lighting_std=ref_cfg.lighting_std,
        resize_interpolation=ref_cfg.resize_interpolation,
        depth_resize_interpolation=ref_cfg.depth_resize_interpolation,
        val_sampling_seed=ref_cfg.val_sampling_seed,
        augment=False,
    )
    print("Dataset: {} images".format(len(dataset)), flush=True)
    return dataset


def extract_views(inp, cfg):
    """Return (RGB in [0,1], sparse depth HxW), matching scripts/evaluate.py."""
    rgb = None
    if cfg.modality in ("rgb", "rgbd"):
        rgb = inp[:3].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        if cfg.rgb_normalize:
            rgb = rgb * IMAGENET_STD + IMAGENET_MEAN
        rgb = np.clip(rgb, 0.0, 1.0)
    if cfg.modality == "rgbd":
        sparse = inp[3].cpu().numpy().astype(np.float32)
    elif cfg.modality == "d":
        sparse = inp[0].cpu().numpy().astype(np.float32)
    else:
        sparse = None
    return rgb, sparse


# ---------------------------------------------------------------------------
# sample selection
# ---------------------------------------------------------------------------

def _dedupe(values):
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def select_indices(args, num_images):
    if args.indices:
        indices = [int(part) for part in args.indices.split(",") if part.strip()]
    elif args.indices_from:
        with open(args.indices_from, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or "index" not in rows[0]:
            raise SystemExit("{} needs an 'index' column".format(args.indices_from))
        if "rmse" in rows[0]:
            rows.sort(key=lambda row: float(row["rmse"]))
        chosen = []
        if args.top > 0:
            worst = rows[-args.top:][::-1]
            chosen.extend(int(row["index"]) for row in worst)
        if args.median and rows:
            chosen.append(int(rows[len(rows) // 2]["index"]))
        if args.best and rows:
            chosen.append(int(rows[0]["index"]))
        indices = _dedupe(chosen)
    else:
        raise SystemExit("Provide --indices or --indices-from")

    if not indices:
        raise SystemExit("No sample indices selected")
    bad = [idx for idx in indices if idx < 0 or idx >= num_images]
    if bad:
        raise SystemExit("indices out of range [0, {}): {}".format(
            num_images, bad))
    return indices


# ---------------------------------------------------------------------------
# metrics / residual hooks
# ---------------------------------------------------------------------------

def image_metrics(pred, gt):
    mask = gt > 0
    if not mask.any():
        return {"rmse": float("nan"), "absrel": float("nan")}
    diff = pred[mask].astype(np.float64) - gt[mask]
    return {
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "absrel": float(np.mean(np.abs(diff) / gt[mask])),
    }


def residual_target(model, cfg, requested):
    """Return (module, kind) for V12, or (None, None) when unavailable."""
    if requested == "edge_head":
        if getattr(model, "edge_head", None) is None:
            raise SystemExit("residual: model has no edge_head")
        return model.edge_head, "edge_head"
    if requested == "refiner":
        if getattr(model, "refiner", None) is None:
            raise SystemExit("residual: model has no refiner")
        return model.refiner, "refiner"
    # auto
    if cfg.refiner != "none" and getattr(model, "refiner", None) is not None:
        return model.refiner, "refiner"
    if cfg.edge_residual and getattr(model, "edge_head", None) is not None:
        return model.edge_head, "edge_head"
    return None, None


def pick_residual_model(configs, requested):
    if requested:
        if requested not in configs:
            raise SystemExit("--residual-model {!r} is not in --checkpoint".format(
                requested))
        return requested
    for name in reversed(list(configs)):
        cfg = configs[name]
        if cfg.refiner != "none" or cfg.edge_residual:
            return name
    return None


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------

def run_models(paths, configs, device, prediction, samples, inputs,
               residual_name, residual_kind):
    for name, path in paths.items():
        cfg = configs[name]
        print("  loading model {:<14s} ...".format(name), flush=True)
        ckpt = _load_checkpoint(path)
        model = build_model(cfg, pretrained=False).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        module, kind = None, None
        handle = None
        captured = {}
        if name == residual_name:
            module, kind = residual_target(model, cfg, residual_kind)
            if module is not None:
                def _hook(_module, module_inputs, module_output):
                    captured["inputs"] = module_inputs
                    captured["output"] = module_output
                handle = module.register_forward_hook(_hook)

        print("    running {} samples ...".format(len(samples)), flush=True)
        with torch.no_grad():
            for sample in samples:
                inp = inputs[sample["index"]].to(device)
                out = model.forward_outputs(inp)
                pred = out[prediction][0, 0].cpu().numpy()
                sample["preds"][name] = pred
                sample["metrics"][name] = image_metrics(pred, sample["gt"])

                if module is not None:
                    if kind == "edge_head":
                        # edge_head(rgb, coarse) -> coarse + residual
                        base = captured["inputs"][1]
                    else:
                        # refiner(coarse, feature, sparse) -> refined
                        base = captured["inputs"][0]
                    post = captured["output"]
                    sample["base"] = base[0, 0].detach().cpu().numpy()
                    sample["module_out"] = post[0, 0].detach().cpu().numpy()
                    sample["residual"] = sample["module_out"] - sample["base"]
                    captured.clear()

        if handle is not None:
            handle.remove()
        del model, ckpt
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("  {}: inference done".format(name), flush=True)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Batch-2 multi-model qualitative figures")
    parser.add_argument("--checkpoint", action="append", required=True,
                        metavar="NAME=PATH",
                        help="repeat for every model; order defines V10 columns")
    parser.add_argument("--indices", default="",
                        help="comma-separated dataset indices")
    parser.add_argument("--indices-from", default="",
                        help="per_image_best.csv with index/rmse columns")
    parser.add_argument("--top", type=int, default=3,
                        help="include the N worst images (default 3)")
    parser.add_argument("--median", type=int, default=1, choices=[0, 1])
    parser.add_argument("--best", type=int, default=1, choices=[0, 1])
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--data-root", default="")
    parser.add_argument("--output-dir", default="figures/qualitative")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prediction", default="refined",
                        choices=["refined", "coarse"])
    parser.add_argument("--signed-model", default="",
                        help="model name used by V11 (default: last)")
    parser.add_argument("--residual-model", default="",
                        help="model name used by V12 (default: auto)")
    parser.add_argument("--residual-module", default="auto",
                        choices=["auto", "edge_head", "refiner"])
    parser.add_argument("--figures", nargs="*", default=["v10", "v11"],
                        choices=["v10", "v11", "v12", "v13", "all"])
    parser.add_argument("--v10-layout", default="grid",
                        choices=["grid", "row"],
                        help="grid = context + 3-column model grid + error grid")
    parser.add_argument("--note", default="",
                        help="footnote added to the V10 grid figure")
    parser.add_argument("--max-contact-samples", type=int, default=5,
                        help="number of rows in compare_grid (default 5)")
    args = parser.parse_args(argv)
    if args.top < 0:
        raise SystemExit("--top must be nonnegative")

    paths = parse_checkpoints(args.checkpoint)
    if not paths:
        raise SystemExit("At least one --checkpoint is required")
    configs = read_configs(paths)
    ref_cfg = validate_shared_config(configs)

    print("Checkpoints:")
    for name, path in paths.items():
        cfg = configs[name]
        print("  {:<14s} {}  (arch={}, decoder={}, refiner={}, "
              "skips={}, edge_head={})".format(
                  name, path, cfg.arch, cfg.decoder, cfg.refiner,
                  cfg.unet_skips, cfg.edge_residual))
    print("Shared input: modality={} num_samples={} sparsifier={} "
          "val_seed={} output={}".format(
              ref_cfg.modality, ref_cfg.num_samples, ref_cfg.sparsifier,
              ref_cfg.val_sampling_seed, ref_cfg.output_size))

    dataset = build_dataset(ref_cfg, args.data_root, args.split)
    indices = select_indices(args, len(dataset))
    print("Selected {} indices: {}".format(len(indices), indices),
          flush=True)

    samples = []
    inputs = {}
    for idx in indices:
        inp, tgt = dataset[idx]
        gt = tgt[0].numpy().astype(np.float32)
        rgb, sparse = extract_views(inp, ref_cfg)
        samples.append({
            "index": int(idx),
            "file": dataset.files[idx],
            "rgb": rgb,
            "sparse": sparse,
            "gt": gt,
            "preds": {},
            "metrics": {},
        })
        inputs[int(idx)] = inp.unsqueeze(0)

    figs = set(args.figures)
    if "all" in figs:
        figs = {"v10", "v11", "v12", "v13"}
    signed_name = args.signed_model or list(paths)[-1]
    if signed_name not in configs:
        raise SystemExit("--signed-model {!r} is not in --checkpoint".format(
            signed_name))
    residual_name = pick_residual_model(configs, args.residual_model) \
        if "v12" in figs else None
    if "v12" in figs and residual_name is None:
        print("V12 skipped: no checkpoint with refiner/edge_head")
        figs.discard("v12")

    device = torch.device(args.device)
    print("Running inference on {} ...".format(device), flush=True)
    run_models(paths, configs, device, args.prediction, samples, inputs,
               residual_name, args.residual_module)

    out_dir = (REPO_ROOT / args.output_dir
               if not Path(args.output_dir).is_absolute()
               else Path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    if "v10" in figs:
        print("Rendering V10 ({} layout) ...".format(
            args.v10_layout), flush=True)
        for sample in samples:
            stem = out_dir / "compare_{:03d}".format(sample["index"])
            if args.v10_layout == "grid":
                render_sample_grid(sample, stem, note=args.note)
            else:
                render_sample_comparison(sample, stem)
        render_all_models_grid(
            samples[:args.max_contact_samples],
            out_dir / "compare_grid")
        print("V10 -> {}".format(out_dir), flush=True)
    if "v11" in figs:
        print("Rendering V11 ...", flush=True)
        render_signed_grid(samples, signed_name,
                           out_dir / "signed_error_grid")
        print("V11 -> {}".format(out_dir / "signed_error_grid.png"),
              flush=True)
    if "v12" in figs:
        residual_samples = [s for s in samples if "residual" in s]
        if residual_samples:
            render_residual_grid(residual_samples, residual_name,
                                 out_dir / "module_residual_grid")
            print("V12 -> {}".format(
                out_dir / "module_residual_grid.png"))
        else:
            print("V12 skipped: no residual captured from {}".format(
                residual_name))
    if "v13" in figs:
        boundary_dir = out_dir.parent / "boundary"
        render_edge_distance(samples, boundary_dir / "edge_distance_error")
        for sample in samples[:args.max_contact_samples]:
            render_boundary_overlay(
                sample, signed_name,
                boundary_dir / "overlay_{:03d}".format(sample["index"]))
        print("V13 -> {}".format(boundary_dir))

    # manifest + per-image metrics
    metrics_rows = []
    for sample in samples:
        for name in paths:
            metric = sample["metrics"][name]
            metrics_rows.append({
                "model": name,
                "index": sample["index"],
                "rmse": metric["rmse"],
                "absrel": metric["absrel"],
                "file": sample["file"],
            })
    with open(out_dir / "per_image_metrics.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "index", "rmse", "absrel", "file"])
        writer.writeheader()
        writer.writerows(metrics_rows)

    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoints": {name: str(path) for name, path in paths.items()},
        "indices": indices,
        "split": args.split,
        "prediction": args.prediction,
        "shared_config": {key: getattr(ref_cfg, key)
                          for key in SHARED_CONFIG_KEYS},
        "figures": sorted(figs),
        "signed_model": signed_name,
        "residual_model": residual_name,
        "per_image": {
            name: {str(sample["index"]): sample["metrics"][name]
                   for sample in samples}
            for name in paths
        },
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\nPer-image metrics on the selected samples "
          "(not the full validation set):")
    print("  {:<14s} {:>10s} {:>10s}".format("model", "mean RMSE", "mean AbsRel"))
    for name in paths:
        rmse = [sample["metrics"][name]["rmse"] for sample in samples]
        absrel = [sample["metrics"][name]["absrel"] for sample in samples]
        print("  {:<14s} {:>10.4f} {:>10.4f}".format(
            name, float(np.nanmean(rmse)), float(np.nanmean(absrel))))
    print("\nWrote {}".format(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
