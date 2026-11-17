#!/usr/bin/env bash
# 预处理：关闭 ImageNet 归一化
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_no_norm --no-rgb-normalize
