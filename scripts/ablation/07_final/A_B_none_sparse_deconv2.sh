#!/usr/bin/env bash
# 组合 B1+D2+F3（按分析.md编号）：轻量化路线
#   B1 = --invalid-mode sparse  稀疏卷积前端
#   D2 = 关闭全部增广（--no-geometric-aug --color-jitter 0）
#   F3 = --decoder deconv2      2层转置卷积解码器（约28M，最轻）
# 注：deconv2 与 --unet-skips 互斥，故不含 A1。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_sparse_deconv2" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --decoder deconv2
