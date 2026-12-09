#!/usr/bin/env bash
# baseline 结构 + lr=0.02：
#   与 baseline 唯一的区别是学习率，用于区分“结构收益”和“学习率收益”。
#   aug 开、ColorJitter 0.4、zero invalid、无 skips，500 uniform，MSE，15 epoch。
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

run_experiment "ab_base_lr02" \
    --lr 0.02
