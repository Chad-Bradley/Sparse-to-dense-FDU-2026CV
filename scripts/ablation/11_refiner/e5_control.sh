#!/usr/bin/env bash
# E5 control：同样从最终 A+B+C 出发，多训 5 epoch，不加 refiner。
# 用于区分 refiner 收益和额外训练收益。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

INIT_CKPT="${INIT_CKPT:-$OUT_DIR/ab_sens_lr02_sd1/best.pth.tar}"
if [[ ! -f "$INIT_CKPT" && "$DRY_RUN" != "1" ]]; then
    echo "✗ 缺少最终 checkpoint: $INIT_CKPT" >&2
    exit 1
fi

run_experiment "ab_edge_refiner_e5_control" \
    --init-checkpoint "$INIT_CKPT" \
    --invalid-mode sparse \
    --unet-skips \
    --no-geometric-aug \
    --color-jitter 0 \
    --lr 0.02 \
    --epochs 5 \
    --joint-lr 0.0001
