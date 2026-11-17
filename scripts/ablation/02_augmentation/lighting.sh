#!/usr/bin/env bash
# 数据增强：开启 AlexNet PCA Lighting（0.1）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_aug_lighting --lighting-std 0.1
