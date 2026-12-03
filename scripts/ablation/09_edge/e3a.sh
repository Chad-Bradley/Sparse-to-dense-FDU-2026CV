#!/usr/bin/env bash
# E3a：full-resolution 边缘感知残差头，zero-init。
# 控制组沿用 E2 的 ab_edge_ft_control_sd0（同样是 3 epoch、lr=1e-4、plain MSE）。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
HEAD_ONLY_EPOCHS="${HEAD_ONLY_EPOCHS:-1}"
LR="${LR:-1e-4}"
HIDDEN="${HIDDEN:-16}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_edge \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --head-only-epochs "${HEAD_ONLY_EPOCHS}" \
  --lr "${LR}" \
  --edge-residual-hidden "${HIDDEN}" \
  --seed "${SEED}" \
  --run-name "ab_edge_head_e3a_sd${SEED}"
