#!/usr/bin/env bash
# 无效点：sparse（掩码卷积前端）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_inv_sparse --invalid-mode sparse
