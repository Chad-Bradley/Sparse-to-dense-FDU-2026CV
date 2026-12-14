# Report figures (Batch 1)

All figures are generated from the **completed runs already on disk**
(`runs/results/` locally; `runs_big/ablations/` on the training server) plus
the boundary-analysis CSV/JSON. No checkpoint is needed for Batch 1.

- Format: PNG (200 dpi) + PDF, English labels.
- Colors: dataviz reference palette, light surface.
- Depth panels keep the shared `vmin/vmax` convention from `s2d/viz.py`.

## Regenerate

```bash
cd s2d_baseline
python -m scripts.plot_ablation_summary     # V1-V4
python -m scripts.plot_analysis             # V5, V6, V7, V9
python -m scripts.plot_boundary_methods     # V8

# On the training server the runs live under runs_big/ablations:
# python -m scripts.plot_ablation_summary --root runs_big/ablations
```

Useful overrides:

```bash
python -m scripts.plot_ablation_summary --root runs/results --out figures
python -m scripts.plot_analysis \
  --analysis-dir runs/results/ab_sens_lr02_sd1/analysis/val/best.pth \
  --per-image runs/results/ab_sens_lr02_sd1/per_image_best.csv
python -m scripts.plot_boundary_methods --csv figures/tables/boundary_methods.csv
```

> `scripts/plot_curves.py` and `scripts/summarize_runs.py` still default to
> `runs/ablations`; pass `--root runs/results` when using them.

## Figure index

| Figure | What it shows | Source data | Script |
|---|---|---|---|
| `ablation/forest_single_factor` | Categorical bar chart: absolute val RMSE, baseline at far left, one color per ablation group, method names on the x-axis, values on the bars. | `_summary/master_canonical_runs.csv` + per-run `config.json` | `plot_ablation_summary.py` (V1) |
| `final_combo/interaction_2x2x2` | A (aug off) × B (sparse) × C (U-Net skips). Shows C removes B's collapse and A+C synergy. | same | V2 |
| `ablation/seed_spread` | Every seed's RMSE for the ablation cells; `sparse` and `no_aug+sparse` highlighted as unstable. | same | V3 |
| `ablation/all_ablations` | All 2×2×2 cells plus `lr=0.005/0.01/0.02`, `batch=16`, `20 ep` in one horizontal bar chart. | same | V5 |
| `ablation/sensitivity` | One bar chart: baseline lr=0.01/0.02 at far left, then lr=0.005/0.01/0.02, epochs 15/20; values on bars. | same | V6 |
| `curves/validation_curves` | Mean ± std validation curves: structure, learning rate, epoch budget, final protocol. | per-run `metrics.csv` | V4 |
| `analysis/stratified_boundary_texture` | RMSE / AbsRel by GT-gradient and RGB-texture bins. Boundary's last bin jumps to 0.395 m. | `analysis/val/best.pth/boundary.csv`, `texture.csv` | `plot_analysis.py` (V5) |
| `analysis/threshold_sweep` | Boundary vs flat RMSE under gradient thresholds; boundary share. At 0.5 the ratio is 4.10×. | `boundary_thresholds.csv` | V6 |
| `analysis/error_tail` | Concentration of squared error (top 1% = 32.3%, top 5% = 63.0%) and error quantiles (61.6% > 0.1 m). | `val/best.pth/boundary_error_distribution.json` | V7 |
| `per_image/failure_distribution` | Per-image RMSE histogram and RMSE vs max scene depth; worst index 342. | `per_image_best.csv` | V9 |
| `boundary/method_dumbbell` | E1/E2/R1/R2/E3a/E5 deltas vs control. Nothing approaches the 5% boundary target; E1 costs +7.1% flat RMSE. | `figures/tables/boundary_methods.csv` | `plot_boundary_methods.py` (V8) |
| `boundary/method_boundary_rmse_bars` | Absolute boundary RMSE by method; each group starts with its own baseline; 3ep groups shaded blue, 5ep group orange; high-res 3ep hatched. | `figures/tables/boundary_methods_abs.csv` | `plot_boundary_abs.py` |
| `boundary/method_flat_rmse_bars` | Same layout for flat RMSE. | `figures/tables/boundary_methods_abs.csv` | `plot_boundary_abs.py` |
| `boundary/method_boundary_flat_bars` | Split bars per method: left half boundary RMSE, right half flat RMSE with no gap; dual y-axes (boundary left, flat right); each group starts with its baseline. | `figures/tables/boundary_methods_abs.csv` | `plot_boundary_abs.py` |

## Tidy tables

| File | Content |
|---|---|
| `tables/final_combo_2x2x2.csv` | 8 cells with factor flags, n, mean/std, seeds, run names |
| `tables/seed_spread.csv` | Per-seed RMSE / AbsRel for the 8 plotted configs |
| `tables/curve_summary.csv` | Final and best epoch per curve panel |
| `tables/worst_images.csv` | Top-10 validation images by RMSE, with file paths (for the server-side qualitative script) |
| `tables/boundary_methods.csv` | Hand-curated method comparison from `BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md` |
| `tables/boundary_methods_delta.csv` | Deltas relative to control |

## Reading notes / caveats

- **Reference differs by panel.** Single-factor and lr=0.01 combo figures use
  `ab_base` (0.1872). The lr=0.02 panel uses `ab_base_lr02` (0.1734). Never mix
  the two protocols in one average.
- **`sparse` and `no_aug+sparse` are unstable.** See `seed_spread` for the
  actual seed values; the final `no_aug+sparse+U-Net` is stable.
- **Gradient / Normal losses collapse** (RMSE ≈ 2.95, Δ ≈ +1478%) and are
  omitted from the forest to keep the axis readable.
- The texture panel is counter-intuitive: error rises with **more** RGB
  texture. Treat it as "depth complexity correlates with texture", not as
  "textureless regions are hard", and discuss it explicitly in the report.
- Values in `boundary_methods.csv` come from the Markdown summary; if new runs
  are added, refresh that CSV rather than editing the plot script.

---

## Batch 2 (server-side qualitative figures)

These need the NYU h5 data and the `.pth.tar` checkpoints, so they run on the
server.  The rendering code is `scripts/_compare_plot.py`; orchestration is
`scripts/compare_models.py`.  Local layout was smoke-tested with synthetic
arrays (not committed).

The training server keeps the results under `runs_big/ablations`; the local
mirror uses `runs/results`.  The wrapper
`scripts/run_compare_models.sh` defaults to `R=runs_big/ablations` and handles
the per-image CSV, so on the server just run:

```bash
bash scripts/run_compare_models.sh
```

The report layout uses **six checkpoints**, arranged as a 3-column grid:

```text
baseline 0.01 | baseline 0.02 | no_aug
sparse   | U-Net     | MaskSkip-S2D 0.02
```

| Panel | Run | Notes |
|---|---|---|
| baseline 0.01 | `ab_base_sd0` | lr=0.01 |
| baseline 0.02 | `ab_base_lr02_sd0` | lr=0.02 |
| no_aug | `ab_aug_none_sd0` | no augmentation, lr=0.01 |
| sparse | `ab_inv_sparse_sd2` | **median seed**, sparse is seed-unstable |
| U-Net | `ab_struct_skip_sd0` | U-Net skips, lr=0.01 |
| MaskSkip-S2D 0.02 | `ab_sens_lr02_sd1` | A+B+C, lr=0.02 |

`sparse` intentionally uses the median seed (`sd2`, 0.198) rather than the
best seed (`sd0`, 0.173), otherwise sparse would look better than baseline; the
figure footnote lists all three seeds (0.173 / 0.198 / 0.577).

The wrapper also writes `compare_grid.png/pdf`, a **5×9 sheet**:
rows = the five selected samples (top 3 failures + median + best), columns =
`RGB / SPARSE / GT / baseline 0.01 / baseline 0.02 / no_aug / sparse / U-Net / MaskSkip-S2D 0.02`.
All panels share one depth scale; no per-cell metrics are drawn (they are in
`per_image_metrics.csv`).

Equivalent explicit command:

```bash
R=runs_big/ablations
python -m scripts.compare_models \
  --checkpoint "baseline 0.01=$R/ab_base_sd0/best.pth.tar" \
  --checkpoint "baseline 0.02=$R/ab_base_lr02_sd0/best.pth.tar" \
  --checkpoint "no_aug=$R/ab_aug_none_sd0/best.pth.tar" \
  --checkpoint "sparse=$R/ab_inv_sparse_sd2/best.pth.tar" \
  --checkpoint "U-Net=$R/ab_struct_skip_sd0/best.pth.tar" \
  --checkpoint "MaskSkip-S2D 0.02=$R/ab_sens_lr02_sd1/best.pth.tar" \
  --indices-from "$R/ab_sens_lr02_sd1/per_image_best.csv" \
  --top 3 --median 1 --best 1 \
  --figures v10 v11 --v10-layout grid \
  --note "single-factor panels are lr=0.01; sparse median seed 0.198 (seeds 0.173/0.198/0.577)." \
  --output-dir figures/qualitative
```

Add `v12 v13` to `--figures` when the matching checkpoints are present.  V12
auto-selects a checkpoint whose config has `refiner != none` or
`edge_residual`; force it with `--residual-model NAME` (NAME must also be one of
the `--checkpoint` entries).  For example:

```bash
--checkpoint e5=runs_big/ablations/ab_edge_refiner_e5_sd0/best.pth.tar \
--residual-model e5 --figures v10 v11 v12 v13
```

Outputs:

| Path | Content |
|---|---|
| `figures/qualitative/compare_<idx>.png` | V10 grid: RGB/SPARSE/GT + 2×3 predictions on the left, metrics table + 2×3 \|err\| on the right |
| `figures/qualitative/compare_grid.png` | V10 **5×9 sheet**: rows = 5 samples, columns = RGB / SPARSE / GT + six models |
| `figures/qualitative/signed_error_grid.png` | V11: signed error grid for `--signed-model` |
| `figures/qualitative/module_residual_grid.png` | V12: pre-module / post-module / residual |
| `figures/boundary/edge_distance_error.png` | V13: pooled \|err\| vs distance to GT boundary |
| `figures/boundary/overlay_<idx>.png` | V13: prediction/error with GT boundary contour |
| `figures/qualitative/per_image_metrics.csv` | per-image metrics on the selected samples |
| `figures/qualitative/manifest.json` | checkpoints, indices, shared config, metric table |

Important: the script aborts if the checkpoints disagree on
`modality / num_samples / sparsifier / max_depth / output_size / rgb_normalize /
val_sampling_seed` — otherwise the sparse observations would differ and the
comparison would be invalid.

---

## 5-minute PPT

| File | Content |
|---|---|
| `S2D_5min_ppt.pptx` | 16:9, 8 main slides + 3 backup slides, speaker notes included |
| `figures/ppt/preview/slide_*.png` | per-slide preview exported from PowerPoint |
| `figures/ppt/architecture.png` | P3: baseline + A/B/C + lr diagram |
| `figures/ppt/baseline_vs_final.png` | P4: 3-bar RMSE comparison |
| `figures/ppt/task_panel.png` | P2: RGB / SPARSE / GT / PRED |
| `figures/ppt/qualitative_342.png` | P8: worst-sample 3×3 crop |
| `PPT_OUTLINE_5MIN.md` | text outline, timings, speaker notes |

`S2D_5min_ppt.pptx` is the authoritative 12-slide version: the user-saved
order, formula cards on slides 2/3/9, and a text summary on slide 12.
`scripts/make_ppt.py` still builds the earlier 11-slide layout; do not
overwrite the deck with it unless you re-apply the slide-order/formula edits.
The `.pptx` was exported through PowerPoint COM only for preview; the deck
itself is built with `python-pptx` and does not need Office to build.
