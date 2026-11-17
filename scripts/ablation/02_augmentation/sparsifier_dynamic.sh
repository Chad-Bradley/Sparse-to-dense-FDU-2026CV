#!/usr/bin/env bash
# 数据增强：动态点数采样（100–1000）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_spars_dynamic --sparsifier dynamic_uniform
