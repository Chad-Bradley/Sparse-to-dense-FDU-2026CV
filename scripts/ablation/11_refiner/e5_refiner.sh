#!/usr/bin/env bash
# E5a：从最终 A+B+C 出发，加 CSPN-lite refiner。
# 3 epoch refiner-only（冻结 backbone）+ 5 epoch joint。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

INIT_CKPT="${INIT_CKPT:-$OUT_DIR/ab_sens_lr02_sd1/best.pth.tar}"
if [[ ! -f "$INIT_CKPT" && "$DRY_RUN" != "1" ]]; then
    echo "✗ 缺少最终 checkpoint: $INIT_CKPT" >&2
    exit 1
fi

run_experiment "ab_edge_refiner_e5" \
    --init-checkpoint "$INIT_CKPT" \
    --refiner cspn-lite \
    --prop-kernel 3 --prop-steps 3 \
    --invalid-mode sparse \
    --unet-skips \
    --no-geometric-aug \
    --color-jitter 0 \
    --lr 0.02 \
    --epochs 8 \
    --refiner-only-epochs 3 \
    --refiner-lr 0.001 \
    --joint-lr 0.0001
