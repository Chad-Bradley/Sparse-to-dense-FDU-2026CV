#!/usr/bin/env bash
# 最终组合矩阵 B+C：保留 baseline 增广 + sparse 无效点 + U-Net skips
#   B = --invalid-mode sparse
#   C = --unet-skips
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_aug_sparse_skip" \
    --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips
