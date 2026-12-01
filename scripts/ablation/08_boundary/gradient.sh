#!/usr/bin/env bash
# E2b：只加梯度辅助项，不加边界加权。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
GRAD_WEIGHT="${GRAD_WEIGHT:-0.1}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_boundary \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --lr "${LR}" \
  --edge-weight 0 --gradient-weight "${GRAD_WEIGHT}" \
  --seed "${SEED}" \
  --run-name "ab_edge_ft_e0_g${GRAD_WEIGHT}_sd${SEED}"
