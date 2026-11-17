#!/usr/bin/env bash
# 数据增强：关闭几何增广和颜色抖动
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_none --no-geometric-aug --color-jitter 0
