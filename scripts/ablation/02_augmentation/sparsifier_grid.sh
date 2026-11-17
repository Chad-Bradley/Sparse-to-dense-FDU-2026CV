#!/usr/bin/env bash
# 数据增强：网格采样（step=10）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_spars_grid --sparsifier grid
