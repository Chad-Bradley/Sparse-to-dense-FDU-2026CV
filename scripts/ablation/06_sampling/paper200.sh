#!/usr/bin/env bash
# 论文/Lua 原版协议：200 个稀疏点
#   p=N/(H*W) 的 Bernoulli 采样（实际有效点约 0.7N）
#   batch 16，20 epoch，lr 0.01 每 5 轮 ×0.2，weight decay 1e-4
#   ImageNet 归一化 + AlexNet PCA Lighting，bicubic 缩放，Nesterov SGD
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_paper200" \
    --sparsifier lua_probabilistic --num-samples 200 \
    --batch-size 16 --epochs 20 \
    --lr 0.01 --lr-step 5 --lr-gamma 0.2 --weight-decay 0.0001 \
    --nesterov \
    --lighting-std 0.1 \
    --geo-resize-height 240 --geo-rotate-deg 2.5 \
    --resize-interpolation bicubic \
    --clip-grad-norm 0
