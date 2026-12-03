#!/usr/bin/env bash
# 组合 A1+B1+D1（按分析.md编号）：
#   A1 = --unet-skips          U-Net 跳连
#   B1 = --invalid-mode sparse 稀疏卷积前端
#   D1 = --no-geometric-aug    只关几何增广，保留基线颜色抖动 0.4
# 上游命名对应 A+B+C 的 nogeo 变体（介于 B_C_aug 与 A_B_C_none 之间）。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_nogeo_sparse_skip" \
    --no-geometric-aug \
    --invalid-mode sparse \
    --unet-skips
