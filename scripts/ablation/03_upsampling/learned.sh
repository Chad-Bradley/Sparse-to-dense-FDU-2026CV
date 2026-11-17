#!/usr/bin/env bash
# 上采样：可学习最终上采样头（upproj）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_up_learned --learned-upsample
