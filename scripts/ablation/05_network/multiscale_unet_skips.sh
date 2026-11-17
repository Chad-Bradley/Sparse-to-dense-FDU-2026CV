#!/usr/bin/env bash
# 网络结构：多尺度 + U-Net 跳连
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_struct_ms_skip --multiscale aspp --unet-skips
