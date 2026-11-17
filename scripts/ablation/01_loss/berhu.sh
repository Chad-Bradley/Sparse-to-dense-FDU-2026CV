#!/usr/bin/env bash
# 损失函数：BerHu（Reverse Huber）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_loss_berhu --criterion berhu
