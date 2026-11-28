#!/usr/bin/env bash
# 最终组合矩阵 A+B+C（最终候选）：关闭增广 + sparse 无效点 + U-Net skips
#   A = --no-geometric-aug --color-jitter 0
#   B = --invalid-mode sparse
#   C = --unet-skips
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse_skip" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips
