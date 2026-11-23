#!/usr/bin/env bash
# 网络结构：CSPN-lite 精炼头（3 轮冻结主网络 + 5 轮联合微调）
# 依赖：同 SEED 的基线 checkpoint <OUT_DIR>/ab_base_sd<SEED>/best.pth.tar
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

# 基线可能因为重跑变成 ab_base_sd0_1 之类的编号目录，取最新的 completed 结果。
BASE_DIR="$(latest_completed_dir "ab_base_sd${SEED}" || true)"
if [[ -z "$BASE_DIR" ]]; then
    BASE_DIR="$OUT_DIR/ab_base_sd${SEED}"
fi
INIT_CKPT="$BASE_DIR/best.pth.tar"
if [[ ! -f "$INIT_CKPT" && "$DRY_RUN" != "1" ]]; then
    echo "✗ 缺少 $INIT_CKPT" >&2
    echo "  请先运行：SEED=$SEED bash scripts/ablation/00_baseline/baseline.sh" >&2
    exit 1
fi

run_experiment "ab_struct_refiner" \
    --refiner cspn-lite \
    --init-checkpoint "$INIT_CKPT" \
    --refiner-only-epochs 3 --epochs 8 \
    --refiner-lr 0.001 --joint-lr 0.0001
