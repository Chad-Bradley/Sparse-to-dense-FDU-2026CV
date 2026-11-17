#!/usr/bin/env bash
# 损失函数：尺度不变
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_loss_scale_inv --criterion scale_inv
