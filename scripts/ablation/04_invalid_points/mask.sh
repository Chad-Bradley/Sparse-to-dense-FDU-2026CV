#!/usr/bin/env bash
# 无效点：mask（附加有效掩码通道）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_inv_mask --invalid-mode mask
