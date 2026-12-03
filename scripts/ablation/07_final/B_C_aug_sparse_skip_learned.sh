#!/usr/bin/env bash
# 组合 A1+B1+F4（按分析.md编号）：保留基线增广
#   A1 = --unet-skips           U-Net 跳连（要求 decoder upproj）
#   B1 = --invalid-mode sparse  稀疏卷积前端
#   F4 = --learned-upsample     可学习最终上采样
# 作为 A_B_C_none_sparse_skip_learned 的增广对照。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_aug_sparse_skip_learned" \
    --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips \
    --learned-upsample
