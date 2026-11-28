#!/usr/bin/env bash
# 最终组合 A+B+C 的 sentinel 变体：
#   A = --no-geometric-aug --color-jitter 0
#   B' = --invalid-mode sentinel --invalid-value -1.0
#   C = --unet-skips
# 先跑 sparse 版；这组作为无效点处理的替代方案。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sentinel_skip" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sentinel --invalid-value -1.0 \
    --unet-skips
