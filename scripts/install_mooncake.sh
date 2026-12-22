#!/usr/bin/env bash
# Install the Mooncake wheel matching the active PyTorch CUDA runtime.
# Usage: `bash scripts/install_mooncake.sh [--dry-run]`
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python psrl/utils/kv_cache/mooncake_install.py "$@"
