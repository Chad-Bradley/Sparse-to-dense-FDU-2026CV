#!/usr/bin/env bash
# 基线：ResNet50 + upproj + RGBD + 500 点 + 归一化 + no-Lighting + MSE
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_base
