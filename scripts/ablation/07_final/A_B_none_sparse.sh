#!/usr/bin/env bash
# 最终组合矩阵 A+B：关闭增广 + sparse 无效点，不加 skips
#   A = --no-geometric-aug --color-jitter 0
#   B = --invalid-mode sparse
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse
