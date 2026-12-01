#!/usr/bin/env bash
# E2 control：只做 plain MSE 微调，不加边界/梯度项。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_boundary \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --lr "${LR}" \
  --edge-weight 0 --gradient-weight 0 \
  --seed "${SEED}" \
  --run-name "ab_edge_ft_control_sd${SEED}"
