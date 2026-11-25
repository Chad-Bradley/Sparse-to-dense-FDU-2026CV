#!/usr/bin/env bash
# PyTorch 原版命令的等价配置，用于“实现正确性”对照，不参与主消融矩阵。
#
# 原版命令：
#   CUDA_VISIBLE_DEVICES=0 python main.py \
#     --data nyudepthv2 --arch resnet50 --decoder upproj --modality rgbd \
#     --num-samples 200 --criterion l2 --epochs 20 --batch-size 16 \
#     --lr 0.01 --weight-decay 1e-4 --workers 10
#
# 对应关系：
#   sparsifier uar          -> --sparsifier probabilistic（p=N/n_valid）
#   criterion l2            -> --criterion mse
#   /255，无归一化/Lighting -> --no-rgb-normalize --lighting-std 0
#   无随机平移              -> --translate-px 0
#   250·s，±5°，nearest    -> geo 默认参数
#   lr ×0.1 / 5 epoch      -> --lr-gamma 0.1
#   原版无梯度裁剪          -> --clip-grad-norm 0
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_parity_pytorch200" \
    --sparsifier probabilistic --num-samples 200 \
    --criterion mse \
    --epochs 20 --batch-size 16 \
    --lr 0.01 --lr-step 5 --lr-gamma 0.1 --weight-decay 0.0001 \
    --no-rgb-normalize --lighting-std 0 --translate-px 0 \
    --geo-resize-height 250 --geo-rotate-deg 5 \
    --resize-interpolation nearest \
    --clip-grad-norm 0
