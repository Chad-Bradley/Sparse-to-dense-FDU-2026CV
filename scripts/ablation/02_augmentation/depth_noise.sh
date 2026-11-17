#!/usr/bin/env bash
# 数据增强：稀疏深度高斯噪声 std=0.05
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_depth_noise --depth-noise-std 0.05
