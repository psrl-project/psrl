#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/harbor/launcher.sh

TRAIN_FILE="${TRAIN_FILE:-outputs/harbor/train.parquet}"
VAL_FILE="${VAL_FILE:-outputs/harbor/val.parquet}"
if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "Missing Harbor training input $TRAIN_FILE." >&2
    exit 1
fi
export TRAIN_FILE="$(realpath "$TRAIN_FILE")"
launch_harbor harbor_grpo "$@"
