#!/usr/bin/env bash
# A+B+C 最终方案的学习率敏感性：lr=0.005
# 默认用 seed 1（最终方案的中间 seed）；可用 SEED=0/2 覆盖。
set -euo pipefail
SEED="${SEED:-1}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_common.sh"

run_experiment "ab_sens_lr005" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips \
    --lr 0.005
