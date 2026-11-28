#!/usr/bin/env bash
# 最终组合矩阵 A+C：关闭增广 + U-Net skips，不改无效点处理
#   A = --no-geometric-aug --color-jitter 0
#   C = --unet-skips
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_skip" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --unet-skips
