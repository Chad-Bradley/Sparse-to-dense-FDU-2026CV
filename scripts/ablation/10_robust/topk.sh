#!/usr/bin/env bash
# R2：MSE(all) + top-5% boundary hard-example MSE。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
WEIGHT="${WEIGHT:-0.01}"
TOPK="${TOPK:-0.05}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_boundary \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --lr "${LR}" \
  --robust-mode topk \
  --robust-weight "${WEIGHT}" \
  --robust-topk "${TOPK}" \
  --seed "${SEED}" \
  --run-name "ab_edge_ft_robust_topk_w${WEIGHT}_sd${SEED}"
