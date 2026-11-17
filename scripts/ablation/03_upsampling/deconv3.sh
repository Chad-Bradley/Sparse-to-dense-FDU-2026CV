#!/usr/bin/env bash
# 上采样：DeConv3（k=3）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_up_deconv3 --decoder deconv3
