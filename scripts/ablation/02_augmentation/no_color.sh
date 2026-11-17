#!/usr/bin/env bash
# 数据增强：关闭 ColorJitter
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_no_color --color-jitter 0
