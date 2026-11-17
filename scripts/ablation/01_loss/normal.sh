#!/usr/bin/env bash
# 损失函数：法向余弦相似度
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_loss_normal --criterion normal
