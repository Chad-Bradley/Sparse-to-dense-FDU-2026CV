#!/usr/bin/env bash
# 组合 B1+D2+F1（按分析.md编号）：无跳连路线
#   B1 = --invalid-mode sparse  稀疏卷积前端
#   D2 = 关闭全部增广（--no-geometric-aug --color-jitter 0）
#   F1 = --decoder upconv       先放大再卷积解码器（约43M）
# 注：upconv 与 --unet-skips 互斥，故不含 A1。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse_upconv" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --decoder upconv
