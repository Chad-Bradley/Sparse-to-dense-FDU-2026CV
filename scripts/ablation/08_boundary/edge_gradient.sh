#!/usr/bin/env bash
# E2c：边界加权 MSE + 梯度辅助项。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
EDGE_WEIGHT="${EDGE_WEIGHT:-1.0}"
GRAD_WEIGHT="${GRAD_WEIGHT:-0.1}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_boundary \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --lr "${LR}" \
  --edge-weight "${EDGE_WEIGHT}" --gradient-weight "${GRAD_WEIGHT}" \
  --seed "${SEED}" \
  --run-name "ab_edge_ft_e${EDGE_WEIGHT}_g${GRAD_WEIGHT}_sd${SEED}"
