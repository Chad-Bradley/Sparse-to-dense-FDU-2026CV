"""Pure rendering helpers for ``scripts/compare_models.py``.

This module deliberately does **not** import torch / h5py, so the layout can be
smoke-tested locally with synthetic arrays.  The server-side script builds the
sample dictionaries and calls these functions.

A ``sample`` is a dict with:

    index    int
    file     str
    rgb      H x W x 3 float in [0, 1] (or None)
    sparse   H x W float (or None)
    gt       H x W float, 0 = invalid
    preds    {model_name: H x W float}
    metrics  {model_name: {"rmse": float, "absrel": float}}

Optional for V12: ``base``, ``module_out``, ``residual`` (all H x W).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# _plot_style sets matplotlib to Agg before pyplot is imported, so this also
# works on a headless server.
from scripts._plot_style import (INK, INK_2, SERIES, SURFACE,
                                 save, style_axes)

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

# --- colormaps ---------------------------------------------------------------
# Depth keeps the repo-wide viridis convention (s2d/viz.py).
DEPTH_CMAP = plt.get_cmap("viridis").copy()
DEPTH_CMAP.set_bad("black")

# Absolute error: one blue hue, light -> dark (dataviz sequential rule).
ERR_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
     "#2370cd", "#1757ac", "#0e3d7e"],
)
ERR_CMAP.set_bad("black")

# Signed error: blue <-> red with a neutral gray midpoint.
SIGNED_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red",
    ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#9dc8f7",
     "#efefef",
     "#f3b3b4", "#ec4647", "#b32b2c", "#7f1d1e"],
)
SIGNED_CMAP.set_bad("black")


# --- small helpers -----------------------------------------------------------

def _valid_bounds(arrays, q=(1.0, 99.0)):
    vals = [np.asarray(a, dtype=np.float32) for a in arrays if a is not None]
    vals = [a[a > 0] for a in vals]
    vals = [a[np.isfinite(a)] for a in vals]
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(vals, q)
    if hi <= lo:
        hi = lo + 1e-3
    return float(lo), float(hi)


def _error_vmax(errors, valid):
    vals = [e[valid & np.isfinite(e)] for e in errors]
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size == 0:
        return 1e-3
    return max(float(np.percentile(vals, 99.0)), 1e-3)


def _signed_vmax(values, valid):
    vals = [np.abs(v)[valid & np.isfinite(v)] for v in values]
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size == 0:
        return 1e-3
    return max(float(np.percentile(vals, 99.0)), 1e-3)


def _show(ax, arr, cmap, vmin, vmax, title=None, norm=None):
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
              interpolation="nearest", aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.0, color=INK, pad=2.5)


def _show_rgb(ax, rgb, title, shape=(228, 304)):
    if rgb is None:
        ax.imshow(np.full((shape[0], shape[1], 3), 0.2))
    else:
        ax.imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest",
                  aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.0, color=INK, pad=2.5)


def _show_depth(ax, depth, vmin, vmax, title, shape=(228, 304)):
    if depth is None:
        ax.imshow(np.zeros((shape[0], shape[1], 3)))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if title:
            ax.set_title(title, fontsize=8.0, color=INK, pad=2.5)
        return
    depth = np.asarray(depth)
    arr = np.ma.masked_where(~(depth > 0), depth)
    _show(ax, arr, DEPTH_CMAP, vmin, vmax, title)


def _show_error(ax, err, valid, vmax, title):
    arr = np.ma.masked_where(~valid, err)
    _show(ax, arr, ERR_CMAP, 0.0, vmax, title)


def _show_signed(ax, signed, valid, vmax, title):
    arr = np.ma.masked_where(~valid, signed)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    _show(ax, arr, SIGNED_CMAP, None, None, title, norm=norm)


def _cax_colorbar(fig, rect, cmap, vmin, vmax, label, norm=None):
    """Colorbar in its own figure rectangle; never steals grid space."""
    sm = ScalarMappable(norm=norm if norm is not None
                        else Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes(rect)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(label, fontsize=7, color=INK_2)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    cb.outline.set_edgecolor("#c2c2c2")
    cb.outline.set_linewidth(0.6)


def _row_label(fig, ax, text, x=0.012, fontsize=7.3):
    y = ax.get_position().y0 + ax.get_position().height / 2.0
    fig.text(x, y, text, rotation=90, fontsize=fontsize,
             color=INK_2, va="center", ha="left")


def _grid(nrows, ncols, panel_w, panel_h, left, right, top, bottom):
    fig = plt.figure(figsize=(panel_w * ncols + 0.75,
                              panel_h * nrows + 0.65),
                     facecolor=SURFACE)
    gs = fig.add_gridspec(
        nrows, ncols, left=left, right=right, top=top, bottom=bottom,
        hspace=0.08, wspace=0.04)
    axes = np.empty((nrows, ncols), dtype=object)
    for i in range(nrows):
        for j in range(ncols):
            axes[i, j] = fig.add_subplot(gs[i, j])
    return fig, axes


# --- V10: one sample, all models --------------------------------------------

def render_sample_comparison(sample, out_stem):
    models = list(sample["preds"])
    ncols = 3 + len(models)
    fig = plt.figure(figsize=(1.8 * ncols + 0.7, 4.0), facecolor=SURFACE)
    gs = fig.add_gridspec(2, ncols, left=0.015, right=0.895, top=0.87,
                          bottom=0.04, hspace=0.10, wspace=0.04)
    top = [fig.add_subplot(gs[0, i]) for i in range(ncols)]
    bot = [fig.add_subplot(gs[1, i]) for i in range(ncols)]

    gt = sample["gt"]
    preds = [sample["preds"][m] for m in models]
    vmin, vmax = _valid_bounds([gt] + preds)
    valid = gt > 0
    errs = [np.abs(p - gt) for p in preds]
    vmax_err = _error_vmax(errs, valid)
    shape = gt.shape

    _show_rgb(top[0], sample.get("rgb"), "RGB", shape)
    _show_depth(top[1], sample.get("sparse"), vmin, vmax, "SPARSE", shape)
    _show_depth(top[2], gt, vmin, vmax, "GT", shape)
    for j, (name, pred) in enumerate(zip(models, preds)):
        metric = sample["metrics"][name]
        _show_depth(top[3 + j], pred, vmin, vmax,
                    "{}\nR {:.3f} | A {:.3f}".format(
                        name, metric["rmse"], metric["absrel"]), shape)
        _show_error(bot[3 + j], errs[j], valid, vmax_err, "|err|")
    for j in range(3):
        bot[j].axis("off")

    _cax_colorbar(fig, [0.91, 0.53, 0.012, 0.30], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.91, 0.12, 0.012, 0.30], ERR_CMAP,
                  0.0, vmax_err, "|err| (m)")
    fig.suptitle("sample {}  |  {}  |  max GT {:.2f} m".format(
        sample["index"], Path(str(sample["file"])).name, float(gt.max())),
        fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    fig.text(0.01, 0.005, "R = image RMSE (m); A = AbsRel",
             fontsize=7, color=INK_2)
    save(fig, out_stem)


# --- V10 grid: context row + 2x3 predictions + 2x3 errors ------------------

def render_sample_grid(sample, out_stem, note=""):
    """Grid layout for 4-6 models.

    Left block:  RGB | SPARSE | GT, then the model predictions in a 3-column
                 grid.
    Right block: a metrics table in the top row, then the matching |err| maps.
    """
    models = list(sample["preds"])
    n_models = len(models)
    model_cols = 3
    model_rows = max(1, int(math.ceil(n_models / model_cols)))
    nrows = 1 + model_rows
    width_ratios = [1, 1, 1, 0.12, 1, 1, 1]

    fig = plt.figure(figsize=(1.65 * 7 + 0.6, 1.75 * nrows + 0.9),
                     facecolor=SURFACE)
    gs = fig.add_gridspec(
        nrows, 7, width_ratios=width_ratios,
        left=0.03, right=0.90, top=0.86, bottom=0.10,
        hspace=0.32, wspace=0.05)

    ctx = [fig.add_subplot(gs[0, j]) for j in range(3)]
    table_ax = fig.add_subplot(gs[0, 4:7])
    pred_axes = {}
    err_axes = {}
    for i, name in enumerate(models):
        row = 1 + i // model_cols
        col = i % model_cols
        pred_axes[name] = fig.add_subplot(gs[row, col])
        err_axes[name] = fig.add_subplot(gs[row, 4 + col])
    for i in range(n_models, model_rows * model_cols):
        row = 1 + i // model_cols
        col = i % model_cols
        fig.add_subplot(gs[row, col]).axis("off")
        fig.add_subplot(gs[row, 4 + col]).axis("off")

    gt = sample["gt"]
    shape = gt.shape
    preds = [sample["preds"][m] for m in models]
    vmin, vmax = _valid_bounds([gt] + preds)
    valid = gt > 0
    errs = {name: np.abs(sample["preds"][name] - gt) for name in models}
    vmax_err = _error_vmax(list(errs.values()), valid)

    _show_rgb(ctx[0], sample.get("rgb"), "RGB", shape)
    _show_depth(ctx[1], sample.get("sparse"), vmin, vmax, "SPARSE", shape)
    _show_depth(ctx[2], gt, vmin, vmax, "GT", shape)

    for name in models:
        metric = sample["metrics"][name]
        _show_depth(pred_axes[name], sample["preds"][name], vmin, vmax,
                    "{}\nR {:.3f} | A {:.3f}".format(
                        name, metric["rmse"], metric["absrel"]), shape)
        _show_error(err_axes[name], errs[name], valid, vmax_err, "|err|")

    # metrics table fills the top-right corner
    table_ax.axis("off")
    cell_text = [[name,
                  "{:.3f}".format(sample["metrics"][name]["rmse"]),
                  "{:.3f}".format(sample["metrics"][name]["absrel"])]
                 for name in models]
    table = table_ax.table(
        cellText=cell_text, colLabels=["model", "RMSE", "AbsRel"],
        loc="center", cellLoc="center", colWidths=[0.56, 0.22, 0.22])
    table.auto_set_font_size(False)
    table.set_fontsize(7)

    _cax_colorbar(fig, [0.91, 0.55, 0.012, 0.28], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.91, 0.12, 0.012, 0.28], ERR_CMAP,
                  0.0, vmax_err, "|err| (m)")

    fig.suptitle("sample {}  |  {}  |  max GT {:.2f} m".format(
        sample["index"], Path(str(sample["file"])).name, float(gt.max())),
        fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    fig.text(0.01, 0.005,
             "R = image RMSE (m); A = AbsRel.  " + note,
             fontsize=7, color=INK_2)
    save(fig, out_stem)


# --- V10b: all samples x all models (5 x 9) ---------------------------------

def render_all_models_grid(samples, out_stem):
    """Rows = selected samples, columns = RGB / SPARSE / GT / every model."""
    samples = list(samples)
    if not samples:
        return
    model_names = list(samples[0]["preds"])
    ncols = 3 + len(model_names)
    nrows = len(samples)
    fig = plt.figure(figsize=(1.45 * ncols + 0.8, 1.15 * nrows + 0.7),
                     facecolor=SURFACE)
    gs = fig.add_gridspec(
        nrows, ncols, left=0.045, right=0.90, top=0.89, bottom=0.05,
        hspace=0.06, wspace=0.03)

    arrays = ([s["gt"] for s in samples]
              + [s["preds"][m] for s in samples for m in model_names])
    vmin, vmax = _valid_bounds(arrays)

    for i, sample in enumerate(samples):
        axes = [fig.add_subplot(gs[i, j]) for j in range(ncols)]
        _show_rgb(axes[0], sample.get("rgb"),
                  "RGB" if i == 0 else None, sample["gt"].shape)
        _show_depth(axes[1], sample.get("sparse"), vmin, vmax,
                    "SPARSE" if i == 0 else None, sample["gt"].shape)
        _show_depth(axes[2], sample["gt"], vmin, vmax,
                    "GT" if i == 0 else None, sample["gt"].shape)
        for j, name in enumerate(model_names):
            _show_depth(axes[3 + j], sample["preds"][name], vmin, vmax,
                        name if i == 0 else None, sample["gt"].shape)
        _row_label(fig, axes[0], "idx {}".format(sample["index"]),
                   x=0.008, fontsize=7)

    _cax_colorbar(fig, [0.92, 0.45, 0.012, 0.40], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    fig.suptitle("all selected samples x all models (shared depth scale)",
                 fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    fig.text(0.045, 0.012,
             "columns: RGB / SPARSE / GT / six configurations; "
             "rows: selected validation samples",
             fontsize=7, color=INK_2)
    save(fig, out_stem)


# --- V10c: compact contact sheet --------------------------------------------

def render_contact_sheet(samples, model_name, out_stem):
    n = len(samples)
    if n == 0:
        return
    fig, axes = _grid(n, 4, panel_w=1.8, panel_h=1.55,
                      left=0.075, right=0.895, top=0.90, bottom=0.03)
    vmin, vmax = _valid_bounds(
        [s["gt"] for s in samples]
        + [s["preds"][model_name] for s in samples])
    errors = [np.abs(s["preds"][model_name] - s["gt"]) for s in samples]
    all_err = [e[s["gt"] > 0] for s, e in zip(samples, errors)]
    all_err = np.concatenate(all_err) if all_err else np.array([])
    vmax_err = (max(float(np.percentile(all_err, 99.0)), 1e-3)
                if all_err.size else 1e-3)

    for i, sample in enumerate(samples):
        gt = sample["gt"]
        pred = sample["preds"][model_name]
        err = np.abs(pred - gt)
        title = None if i else "RGB"
        _show_rgb(axes[i, 0], sample.get("rgb"), title, gt.shape)
        _show_depth(axes[i, 1], gt, vmin, vmax,
                    None if i else "GT", gt.shape)
        _show_depth(axes[i, 2], pred, vmin, vmax,
                    None if i else model_name, gt.shape)
        _show_error(axes[i, 3], err, gt > 0, vmax_err,
                    None if i else "|err|")
        _row_label(fig, axes[i, 0], "idx {}".format(sample["index"]))

    fig.suptitle("model comparison: {} (pooled depth/error scales)".format(
        model_name), fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    _cax_colorbar(fig, [0.905, 0.54, 0.012, 0.32], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.905, 0.10, 0.012, 0.32], ERR_CMAP,
                  0.0, vmax_err, "|err| (m)")
    save(fig, out_stem)


# --- V11: signed error grid --------------------------------------------------

def render_signed_grid(samples, model_name, out_stem):
    n = len(samples)
    if n == 0:
        return
    fig, axes = _grid(n, 4, panel_w=1.9, panel_h=1.75,
                      left=0.075, right=0.895, top=0.90, bottom=0.03)

    preds = [s["preds"][model_name] for s in samples]
    vmin, vmax = _valid_bounds([s["gt"] for s in samples] + preds)
    signed = [p - s["gt"] for s, p in zip(samples, preds)]
    valids = [s["gt"] > 0 for s in samples]
    svmax = _signed_vmax(signed, np.logical_or.reduce(valids))

    for i, (sample, pred, signed_i, valid) in enumerate(
            zip(samples, preds, signed, valids)):
        _show_rgb(axes[i, 0], sample.get("rgb"),
                  None if i else "RGB", sample["gt"].shape)
        _show_depth(axes[i, 1], sample["gt"], vmin, vmax,
                    None if i else "GT", sample["gt"].shape)
        _show_depth(axes[i, 2], pred, vmin, vmax,
                    None if i else "{} pred".format(model_name),
                    sample["gt"].shape)
        _show_signed(axes[i, 3], signed_i, valid, svmax,
                     None if i else "signed error (pred - GT)")
        _row_label(fig, axes[i, 0], "idx {}".format(sample["index"]))

    fig.suptitle("Signed error: {} (blue = too near, red = too far)".format(
        model_name), fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    _cax_colorbar(fig, [0.905, 0.54, 0.012, 0.32], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.905, 0.10, 0.012, 0.32], SIGNED_CMAP,
                  -svmax, svmax, "pred - GT (m)",
                  norm=TwoSlopeNorm(vcenter=0.0, vmin=-svmax, vmax=svmax))
    save(fig, out_stem)


# --- V12: coarse / refined / residual ---------------------------------------

def render_residual_grid(samples, model_name, out_stem):
    samples = [s for s in samples if "residual" in s]
    n = len(samples)
    if n == 0:
        return
    fig, axes = _grid(n, 4, panel_w=1.9, panel_h=1.75,
                      left=0.095, right=0.895, top=0.90, bottom=0.03)

    vmin, vmax = _valid_bounds(
        [s["base"] for s in samples] + [s["module_out"] for s in samples])
    rvmax = _signed_vmax([s["residual"] for s in samples],
                         np.logical_or.reduce([s["gt"] > 0 for s in samples]))

    for i, sample in enumerate(samples):
        _show_rgb(axes[i, 0], sample.get("rgb"),
                  None if i else "RGB", sample["gt"].shape)
        _show_depth(axes[i, 1], sample["base"], vmin, vmax,
                    None if i else "pre-module coarse", sample["gt"].shape)
        _show_depth(axes[i, 2], sample["module_out"], vmin, vmax,
                    None if i else "post-module", sample["gt"].shape)
        _show_signed(axes[i, 3], sample["residual"], sample["gt"] > 0,
                     rvmax, None if i else "residual (post - pre)")
        mean_abs = float(np.mean(
            np.abs(sample["residual"][sample["gt"] > 0])))
        _row_label(fig, axes[i, 0],
                   "idx {} | mean|res| {:.4f}".format(
                       sample["index"], mean_abs), x=0.012, fontsize=7.0)

    fig.suptitle("Module residual: {} (near-black = module barely changes "
                 "the coarse depth)".format(model_name),
                 fontsize=10, color=INK, x=0.01, y=0.99, ha="left")
    _cax_colorbar(fig, [0.905, 0.54, 0.012, 0.32], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.905, 0.10, 0.012, 0.32], SIGNED_CMAP,
                  -rvmax, rvmax, "post - pre (m)",
                  norm=TwoSlopeNorm(vcenter=0.0, vmin=-rvmax, vmax=rvmax))
    save(fig, out_stem)


# --- V13: distance-to-boundary error halo -----------------------------------

def render_edge_distance(samples, out_stem, threshold=0.5, max_dist=20):
    """Pooled |err| as a function of distance to the nearest GT boundary."""
    import cv2

    from s2d.analysis import gradient_magnitude

    names = list(samples[0]["preds"])
    sums = {name: np.zeros(max_dist, dtype=np.float64) for name in names}
    counts = {name: np.zeros(max_dist, dtype=np.float64) for name in names}

    for sample in samples:
        gt = sample["gt"]
        valid = gt > 0
        grad = gradient_magnitude(gt)
        boundary = valid & (grad >= threshold)
        if not boundary.any():
            continue
        dist = cv2.distanceTransform((~boundary).astype(np.uint8),
                                     cv2.DIST_L2, 3)
        bins = np.floor(dist).astype(np.int32)
        sel = valid & (bins < max_dist)
        for name in names:
            err = np.abs(sample["preds"][name] - gt)
            np.add.at(sums[name], bins[sel], err[sel])
            np.add.at(counts[name], bins[sel], 1)

    fig, ax = plt.subplots(figsize=(7.8, 4.2), facecolor=SURFACE)
    x = np.arange(max_dist) + 0.5
    for i, name in enumerate(names):
        y = np.divide(sums[name], counts[name],
                      out=np.full(max_dist, np.nan), where=counts[name] > 0)
        ax.plot(x, y, "-o", color=SERIES[i % len(SERIES)], markersize=4,
                label=name)
    ax.set_xlabel("distance to nearest GT boundary (px)")
    ax.set_ylabel("pooled mean |err| (m)")
    ax.set_title("Error halo around depth boundaries (threshold {:.2f})".format(
        threshold), loc="left")
    style_axes(ax)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, out_stem)


def render_boundary_overlay(sample, model_name, out_stem, threshold=0.5):
    """RGB | GT | pred | |err|, with the GT boundary drawn as a white contour."""
    from s2d.analysis import gradient_magnitude

    gt = sample["gt"]
    pred = sample["preds"][model_name]
    err = np.abs(pred - gt)
    valid = gt > 0
    grad = gradient_magnitude(gt)
    vmin, vmax = _valid_bounds([gt, pred])
    vmax_err = _error_vmax([err], valid)

    fig, axes = plt.subplots(1, 4, figsize=(4 * 2.0 + 0.7, 2.5),
                             facecolor=SURFACE)
    fig.subplots_adjust(left=0.03, right=0.88, top=0.84, bottom=0.05,
                        wspace=0.04)
    _show_rgb(axes[0], sample.get("rgb"), "RGB", gt.shape)
    _show_depth(axes[1], gt, vmin, vmax, "GT", gt.shape)
    _show_depth(axes[2], pred, vmin, vmax, "{} pred".format(model_name),
                gt.shape)
    _show_error(axes[3], err, valid, vmax_err, "|err| + boundary")
    for ax in axes[1:]:
        ax.contour(grad, levels=[threshold], colors="white",
                   linewidths=0.6, alpha=0.9)

    fig.suptitle("sample {}  |  {}  |  white = GT boundary".format(
        sample["index"], Path(str(sample["file"])).name),
        fontsize=9, color=INK, x=0.01, y=0.99, ha="left")
    _cax_colorbar(fig, [0.895, 0.55, 0.012, 0.28], DEPTH_CMAP,
                  vmin, vmax, "depth (m)")
    _cax_colorbar(fig, [0.895, 0.13, 0.012, 0.28], ERR_CMAP,
                  0.0, vmax_err, "|err| (m)")
    save(fig, out_stem)
