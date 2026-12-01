#!/usr/bin/env bash
# A+B+C 最终方案的 epoch 敏感性：epochs=20
# 默认用 seed 1；可用 SEED=0/2 覆盖。
set -euo pipefail
SEED="${SEED:-1}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_common.sh"

run_experiment "ab_sens_epochs20" \
    --no-geometric-aug --color-jitter 0 --translate-px 0 \
    --invalid-mode sparse \
    --unet-skips \
    --epochs 20
