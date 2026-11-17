#!/usr/bin/env bash
# 数据增强：开启 ±20 像素随机平移
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_translate20 --translate-px 20
