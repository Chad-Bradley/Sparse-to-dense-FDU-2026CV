#!/usr/bin/env bash
# 组合 B1+D2+F1+F4（按分析.md编号）：轻解码器+强输出头
#   B1 = --invalid-mode sparse  稀疏卷积前端
#   D2 = 关闭全部增广（--no-geometric-aug --color-jitter 0）
#   F1 = --decoder upconv       先放大再卷积解码器（约43M）
#   F4 = --learned-upsample     可学习最终上采样
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse_upconv_learned" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --decoder upconv \
    --learned-upsample
