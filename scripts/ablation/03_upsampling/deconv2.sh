#!/usr/bin/env bash
# 上采样：DeConv2（k=2）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_up_deconv2 --decoder deconv2
