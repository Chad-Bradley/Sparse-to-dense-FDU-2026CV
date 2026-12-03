#!/usr/bin/env bash
# 组合 A1+B1+D2+F4（按分析.md编号）：
#   A1 = --unet-skips           U-Net 跳连（要求 decoder upproj）
#   B1 = --invalid-mode sparse  稀疏卷积前端
#   D2 = 关闭全部增广（--no-geometric-aug --color-jitter 0）
#   F4 = --learned-upsample     可学习最终上采样
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse_skip_learned" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips \
    --learned-upsample
