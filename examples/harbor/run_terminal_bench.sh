#!/usr/bin/env bash
# Prepare Terminal-Bench 2.0 and run one PSRL validation pass.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUTPUT_DIR="${OUTPUT_DIR:-outputs/harbor/terminal_bench}"
source examples/harbor/launcher.sh

tasks=()
prepare_only=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --task)
            tasks+=(--task "${2:?Provide a Terminal-Bench task directory name.}")
            shift 2
            ;;
        --prepare-only)
            prepare_only=true
            shift
            ;;
        *) break ;;
    esac
done

VAL_FILE="$OUTPUT_DIR/val.parquet"
"$HARBOR_WORKER_PYTHON" -m examples.harbor.prepare_data \
    --task-root "$HARBOR_TASK_ROOT" --data-source terminal-bench@2.0 \
    "${tasks[@]}" --output "$VAL_FILE"
echo "Terminal-Bench validation data $VAL_FILE"
if [[ "$prepare_only" == true ]]; then
    exit 0
fi

launch_harbor terminal_bench "$@" trainer.val_only=true trainer.val_before_train=true
