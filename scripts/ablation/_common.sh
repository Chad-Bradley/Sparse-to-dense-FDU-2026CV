#!/usr/bin/env bash
# 消融实验公共配置：统一的基线参数 + run_experiment 辅助函数。
# 由各实验脚本 source，不直接执行。
#
# 基线（所有实验的参照）：
#   ResNet50 + upproj + RGBD + 500 点
#   ImageNet 归一化开 + Lighting 关 + MSE
#   训练增广：几何增广开 + ColorJitter 0.4；translate 0、depth noise 0、uniform
#
# 可用环境变量：
#   PYTHON GPU ARCH DATA_ROOT OUT_DIR EPOCHS BATCH_SIZE WORKERS
#   SEED VAL_SAMPLING_SEED CLIP_GRAD_NORM SKIP_EXISTING DRY_RUN SMOKE
#   PRETRAIN EXTRA_ARGS（追加到训练命令末尾，空格分隔）

set -euo pipefail

_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$_COMMON_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
ARCH="${ARCH:-resnet50}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
DATA_ROOT="${DATA_ROOT:-${S2D_DATA_ROOT:-}}"
OUT_DIR="${OUT_DIR:-${S2D_RUNS:-$REPO_ROOT/runs}/ablations}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-10}"
SEED="${SEED:-0}"
VAL_SAMPLING_SEED="${VAL_SAMPLING_SEED:-0}"
# 消融统一开启梯度裁剪；sparse 无效点前端不加会很快发散成 NaN。
CLIP_GRAD_NORM="${CLIP_GRAD_NORM:-1.0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE="${SMOKE:-0}"
PRETRAIN="${PRETRAIN:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$OUT_DIR/logs"

if [[ "$DRY_RUN" != "1" ]] && ! "$PYTHON" -c "import torch" >/dev/null 2>&1; then
    echo "✗ $PYTHON 无法 import torch；请先激活 conda 环境（例如 conda activate s2d）" >&2
    exit 1
fi

BASE_ARGS=(
    --arch "$ARCH"
    --decoder upproj
    --modality rgbd
    --num-samples 500
    --criterion mse
    --lighting-std 0
    --translate-px 0
    --color-jitter 0.4
    --depth-noise-std 0
    --sparsifier uniform
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --lr 0.01 --lr-step 5 --lr-gamma 0.1
    --clip-grad-norm "$CLIP_GRAD_NORM"
    --metric-reduction image
    --workers "$WORKERS"
    --val-sampling-seed "$VAL_SAMPLING_SEED"
    --out-dir "$OUT_DIR"
)
if [[ -n "$DATA_ROOT" ]]; then
    BASE_ARGS+=(--data-root "$DATA_ROOT")
fi
if [[ "$PRETRAIN" != "1" ]]; then
    BASE_ARGS+=(--no-pretrain)
fi
if [[ "$SMOKE" == "1" ]]; then
    BASE_ARGS+=(--limit-train 64 --limit-val 64 --epochs 2 --workers 0)
fi

# 查找某个实验最新的 completed 目录（base 或 base_1/base_2...）。
latest_completed_dir() {
    local base="$1"
    local d
    while IFS= read -r d; do
        [[ -d "$d" ]] || continue
        if [[ -f "$d/summary.json" ]] \
           && grep -q '"status": "completed"' "$d/summary.json"; then
            printf '%s\n' "$d"
            return 0
        fi
    done < <(ls -1dt "$OUT_DIR/$base" "$OUT_DIR/${base}"_* 2>/dev/null)
    return 1
}

# 用法：run_experiment <run_name_prefix> [覆盖基线的参数...]
# 目录为 <OUT_DIR>/<run_name_prefix>_sd<SEED>/；已存在时自动追加 _1/_2/...
run_experiment() {
    local base_name="$1"
    shift

    local base_run="${base_name}_sd${SEED}"
    local run_name="$base_run"

    if [[ "$DRY_RUN" != "1" ]]; then
        # 已有 completed 结果且允许跳过时，直接跳过；
        # 其余被占用的目录（失败/中断/强制重跑）自动换下一个编号。
        local completed=""
        shopt -s nullglob
        local candidates=("$OUT_DIR/$base_run" "$OUT_DIR/${base_run}"_*)
        shopt -u nullglob
        for d in "${candidates[@]}"; do
            if [[ -d "$d" && -f "$d/summary.json" ]] \
               && grep -q '"status": "completed"' "$d/summary.json"; then
                completed="$d"
                break
            fi
        done
        if [[ -n "$completed" && "$SKIP_EXISTING" == "1" ]]; then
            echo "[skip] $(basename "$completed") 已完成（summary.json: completed）"
            return 0
        fi
        if [[ -d "$OUT_DIR/$run_name" ]]; then
            local i=1
            while [[ -d "$OUT_DIR/${base_run}_${i}" ]]; do
                i=$((i + 1))
            done
            run_name="${base_run}_${i}"
            echo "[new] $base_run 已存在，改用 $run_name"
        fi
    fi
    local run_dir="$OUT_DIR/$run_name"

    local cmd=("$PYTHON" -u -m scripts.train "${BASE_ARGS[@]}"
               --seed "$SEED" --run-name "$run_name" "$@")
    if [[ -n "$EXTRA_ARGS" ]]; then
        # shellcheck disable=SC2206
        cmd+=($EXTRA_ARGS)
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[dry] $run_name"
        printf '      %s\n' "${cmd[*]}"
        return 0
    fi

    local log_file="$OUT_DIR/logs/$run_name.log"
    # 把脚本标题和训练输出一起 tee：控制台和 log 文件内容一致。
    if {
        echo ""
        echo "=================================================================="
        echo "==> $run_name"
        echo "=================================================================="
        "${cmd[@]}" 2>&1
    } | tee "$log_file"; then
        :
    else
        local status=$?
        local msg="! $run_name 失败（退出码 $status）"
        echo "$msg" >&2
        echo "$msg" >> "$log_file"
        exit "$status"
    fi
}
