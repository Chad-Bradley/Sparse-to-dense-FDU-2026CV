#!/usr/bin/env bash
# A+B+C + multiscale 变体：
#   A = none（关闭几何增广 + ColorJitter）
#   B = invalid-mode sparse
#   C = unet-skips
#   + multiscale aspp
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_msskip_sparse" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips \
    --multiscale aspp
