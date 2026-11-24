#!/usr/bin/env bash
# 论文协议：20 个稀疏点（Bernoulli p=20/n_valid）
# batch 16，20 epoch，lr 0.01 每 5 轮 ×0.2，weight decay 1e-4
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_paper20" \
    --sparsifier probabilistic --num-samples 20 \
    --batch-size 16 --epochs 20 \
    --lr 0.01 --lr-step 5 --lr-gamma 0.2 --weight-decay 0.0001 \
    --clip-grad-norm 0
