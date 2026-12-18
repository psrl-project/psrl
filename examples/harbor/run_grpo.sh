#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PSRL_PATH="$PWD"
export HF_MODEL_PATH="${HF_MODEL_PATH:?Set HF_MODEL_PATH to a local chat model.}"
export HARBOR_TASK_ROOT="${HARBOR_TASK_ROOT:?Set HARBOR_TASK_ROOT to the materialized task tree.}"
export HARBOR_WORKER_PYTHON="${HARBOR_WORKER_PYTHON:-$(command -v python)}"
export PSRL_P3B_ENDPOINT="${PSRL_P3B_ENDPOINT:?Set PSRL_P3B_ENDPOINT to the P3B control service.}"
export TRAIN_FILE="${TRAIN_FILE:-outputs/harbor/train.parquet}"
export VAL_FILE="${VAL_FILE:-outputs/harbor/val.parquet}"
for path in "$HF_MODEL_PATH" "$HARBOR_TASK_ROOT" "$HARBOR_WORKER_PYTHON" "$TRAIN_FILE" "$VAL_FILE"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing Harbor training input $path." >&2
        exit 1
    fi
done

export HF_MODEL_PATH="$(realpath "$HF_MODEL_PATH")"
export HARBOR_TASK_ROOT="$(realpath "$HARBOR_TASK_ROOT")"
# Keep the virtual environment path intact when its interpreter is a symbolic link.
export HARBOR_WORKER_PYTHON="$(realpath -s "$HARBOR_WORKER_PYTHON")"
export TRAIN_FILE="$(realpath "$TRAIN_FILE")"
export VAL_FILE="$(realpath "$VAL_FILE")"
export OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-outputs/harbor}")"
export LOCAL_IP="${LOCAL_IP:-$(python -c 'from ray.util import get_node_ip_address; print(get_node_ip_address())')}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR/logs"
log_file="$OUTPUT_DIR/logs/grpo-$(date +%Y%m%d-%H%M%S).log"
echo "Training log $log_file"
python -m psrl.trainer.main_ppo --config-dir "$PWD/examples/harbor/config" --config-name harbor_grpo "$@" 2>&1 | tee "$log_file"
