#!/usr/bin/env bash
# Batch 2, six-model V10 grid + V11 signed error.
#
# Per-sample layout (3-column grid, row-major):
#   baseline 0.01 | baseline 0.02 | no_aug
#   sparse   | U-Net     | MaskSkip-S2D 0.02
#
# Also writes compare_grid.png/pdf: 5 rows (samples) x 9 columns
#   RGB | SPARSE | GT | the six checkpoints above.
#
# Server result root defaults to runs_big/ablations (local mirror:
# runs/results). Override with R=... if needed.
#
# Usage:
#   bash scripts/run_compare_models.sh
#
# Optional overrides:
#   R=runs_big/ablations OUT=figures/qualitative FIGURES="v10 v11" \
#       V10_LAYOUT=grid bash scripts/run_compare_models.sh
#
# For V12/V13, add the E5/E3a checkpoint and --residual-model, e.g.:
#   --checkpoint e5="$R/ab_edge_refiner_e5_sd0/best.pth.tar" \
#   --residual-model e5 --figures v10 v11 v12 v13
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

R="${R:-runs_big/ablations}"
OUT="${OUT:-figures/qualitative}"
FIGURES="${FIGURES:-v10 v11}"
DEVICE="${DEVICE:-cuda}"
V10_LAYOUT="${V10_LAYOUT:-grid}"
PER_IMAGE="${PER_IMAGE:-$R/ab_sens_lr02_sd1/per_image_best.csv}"
NOTE="${NOTE:-single-factor panels are lr=0.01; MaskSkip-S2D 0.02 is lr=0.02. sparse is seed-unstable: median seed shown (seeds 0.173 / 0.198 / 0.577).}"

CKPTS=(
  "baseline 0.01=$R/ab_base_sd0/best.pth.tar"
  "baseline 0.02=$R/ab_base_lr02_sd0/best.pth.tar"
  "no_aug=$R/ab_aug_none_sd0/best.pth.tar"
  "sparse=$R/ab_inv_sparse_sd2/best.pth.tar"
  "U-Net=$R/ab_struct_skip_sd0/best.pth.tar"
  "MaskSkip-S2D 0.02=$R/ab_sens_lr02_sd1/best.pth.tar"
)

ARGS=()
for entry in "${CKPTS[@]}"; do
  path="${entry#*=}"
  if [[ ! -f "$path" ]]; then
    echo "missing checkpoint: $path" >&2
    echo "check the run directory names under: $R" >&2
    exit 1
  fi
  ARGS+=(--checkpoint "$entry")
done

if [[ -f "$PER_IMAGE" ]]; then
  SELECT=(--indices-from "$PER_IMAGE" --top 3 --median 1 --best 1)
else
  echo "warning: $PER_IMAGE not found; falling back to fixed val indices." >&2
  SELECT=(--indices "${INDICES:-342,48,45,184,23}")
fi

echo "R=$R"
echo "figures=$FIGURES  layout=$V10_LAYOUT  device=$DEVICE  out=$OUT"
printf 'checkpoint: %s\n' "${CKPTS[@]}"

python -m scripts.compare_models \
  "${ARGS[@]}" \
  "${SELECT[@]}" \
  --figures $FIGURES \
  --v10-layout "$V10_LAYOUT" \
  --note "$NOTE" \
  --device "$DEVICE" \
  --output-dir "$OUT"
