#!/usr/bin/env bash
# 数据增强：关闭几何增广（缩放/旋转/翻转）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_no_geometry --no-geometric-aug
