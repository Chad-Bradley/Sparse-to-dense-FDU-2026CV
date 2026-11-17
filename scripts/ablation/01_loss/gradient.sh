#!/usr/bin/env bash
# 损失函数：梯度幅值匹配
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_loss_gradient --criterion gradient
