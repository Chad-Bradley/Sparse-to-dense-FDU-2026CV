#!/usr/bin/env bash
# 上采样：UpConv（Unpool + 5×5 conv）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_up_upconv --decoder upconv
