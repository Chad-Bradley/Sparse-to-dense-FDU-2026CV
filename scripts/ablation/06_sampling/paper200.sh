#!/usr/bin/env bash
# 论文/Lua 原版协议：200 个稀疏点
#   p=N/(H*W) 的 Bernoulli 采样（实际有效点约 0.7N）
#   batch 16，20 epoch，lr 0.01 每 5 轮 ×0.2，weight decay 1e-4
#   ImageNet 归一化 + AlexNet PCA Lighting，RGB bicubic，深度 nearest，Nesterov SGD
# 原版没有梯度裁剪；这里默认继承 CLIP_GRAD_NORM=1.0，避免早期发散。
# 要严格复现原版：CLIP_GRAD_NORM=0 bash <这个脚本>
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_paper_lua200" \
    --sparsifier lua_probabilistic --num-samples 200 \
    --batch-size 16 --epochs 20 \
    --lr 0.01 --lr-step 5 --lr-gamma 0.2 --weight-decay 0.0001 \
    --nesterov \
    --lighting-std 0.1 \
    --geo-resize-height 240 --geo-rotate-deg 2.5 \
    --resize-interpolation bicubic \
    --depth-resize-interpolation nearest
