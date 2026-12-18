#!/usr/bin/env bash
# Shared environment for the Harbor recipes. Source from the repository root.
export PSRL_PATH="$PWD"
export HARBOR_TASK_ROOT="${HARBOR_TASK_ROOT:?Set HARBOR_TASK_ROOT to the materialized task tree.}"
export HARBOR_WORKER_PYTHON="${HARBOR_WORKER_PYTHON:-$(command -v python)}"
if [[ ! -d "$HARBOR_TASK_ROOT" || ! -x "$HARBOR_WORKER_PYTHON" ]]; then
    echo "Check HARBOR_TASK_ROOT and HARBOR_WORKER_PYTHON." >&2
    exit 1
fi

export HARBOR_TASK_ROOT="$(realpath "$HARBOR_TASK_ROOT")"
# Preserve the virtual environment when its interpreter is a symbolic link.
export HARBOR_WORKER_PYTHON="$(realpath -s "$HARBOR_WORKER_PYTHON")"
export OUTPUT_DIR="$(realpath -m "${OUTPUT_DIR:-outputs/harbor}")"

launch_harbor() {
    local recipe="$1" log_file
    shift
    export HF_MODEL_PATH="${HF_MODEL_PATH:?Set HF_MODEL_PATH to a local chat model.}"
    export PSRL_P3B_ENDPOINT="${PSRL_P3B_ENDPOINT:?Set PSRL_P3B_ENDPOINT to the P3B control service.}"
    if [[ ! -d "$HF_MODEL_PATH" || ! -f "$VAL_FILE" ]]; then
        echo "Check HF_MODEL_PATH and VAL_FILE." >&2
        exit 1
    fi

    export HF_MODEL_PATH="$(realpath "$HF_MODEL_PATH")"
    export VAL_FILE="$(realpath "$VAL_FILE")"
    export LOCAL_IP="${LOCAL_IP:-$(python -c 'from ray.util import get_node_ip_address; print(get_node_ip_address())')}"
    export WANDB_MODE="${WANDB_MODE:-offline}"
    export LITELLM_LOCAL_MODEL_COST_MAP=True
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export PYTHONUNBUFFERED=1

    mkdir -p "$OUTPUT_DIR/logs"
    log_file="$OUTPUT_DIR/logs/$recipe-$(date +%Y%m%d-%H%M%S).log"
    echo "Harbor log $log_file"
    python -m psrl.trainer.main_ppo --config-dir "$PWD/examples/harbor/config" --config-name "$recipe" "$@" 2>&1 | tee "$log_file"
}
