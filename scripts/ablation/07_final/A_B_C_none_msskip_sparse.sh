#!/usr/bin/env bash
# 组合 A2+B1+D2（按分析.md编号）：
#   A2 = --multiscale aspp --unet-skips  跳连+ASPP 多尺度（ms_skip）
#   B1 = --invalid-mode sparse           稀疏卷积前端
#   D2 = 关闭全部增广（--no-geometric-aug --color-jitter 0）
# 作为 A_B_C_none_sparse_skip（A1+B1+D2）的结构替换对照：
# 验证 ASPP 在最优组合里是否还有增量。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_final_none_msskip_sparse" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --multiscale aspp --unet-skips
