#!/usr/bin/env bash
# 网络结构：多尺度上下文（ASPP-lite）
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
run_experiment ab_struct_ms --multiscale aspp
