#!/usr/bin/env bash
# R1：MSE + BerHu(boundary)，降低极端边界误差的平方权重。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
WEIGHT="${WEIGHT:-0.05}"
C="${C:-0.5}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_boundary \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" --lr "${LR}" \
  --robust-mode berhu \
  --robust-weight "${WEIGHT}" \
  --robust-c "${C}" \
  --seed "${SEED}" \
  --run-name "ab_edge_ft_robust_berhu_w${WEIGHT}_sd${SEED}"
