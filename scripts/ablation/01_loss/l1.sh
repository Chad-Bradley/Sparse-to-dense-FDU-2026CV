#!/usr/bin/env bash
# 损失函数：L1（基线为 MSE）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_loss_l1 --criterion l1
