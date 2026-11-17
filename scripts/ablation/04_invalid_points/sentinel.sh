#!/usr/bin/env bash
# 无效点：sentinel（无效位置填 -1.0）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_inv_sentinel --invalid-mode sentinel --invalid-value -1.0
