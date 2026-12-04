#!/usr/bin/env bash
# E3b：在 decoder 后加一级 UpProj，输出 256×320，再 resize 到 228×304。
set -euo pipefail
cd "$(dirname "$0")/../../.."

SEED="${SEED:-0}"
RUNS_ROOT="${S2D_RUNS:-runs}"
CKPT="${CKPT:-${RUNS_ROOT}/ablations/ab_sens_lr02_sd1/best.pth.tar}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
OUT_DIR="${OUT_DIR:-${RUNS_ROOT}/ablations}"

python -u -m scripts.finetune_edge \
  --checkpoint "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --head-only-epochs 0 \
  --lr "${LR}" \
  --high-res-head \
  --seed "${SEED}" \
  --run-name "ab_edge_highres_e3b_sd${SEED}"
