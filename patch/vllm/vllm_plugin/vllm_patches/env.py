"""Shared environment parsing and memory-region tags for TMS vLLM patches."""

from __future__ import annotations

import os

PSRL_VLLM_PATCHES_ENV = "PSRL_VLLM_PATCHES"
TMS_MODE = "TMS"
TMS_GRAPH_MODE = "TMS:GRAPH"
VALID_TMS_MODES = frozenset({TMS_MODE, TMS_GRAPH_MODE})

WEIGHTS_TAG = "weights"
KV_CACHE_TAG = "kv_cache"
GRAPH_TAG = "graph"


def tms_mode() -> str:
    """Return the normalized value of ``PSRL_VLLM_PATCHES``."""
    return os.environ.get(PSRL_VLLM_PATCHES_ENV, "").strip()


def tms_enabled() -> bool:
    """Return whether ``PSRL_VLLM_PATCHES`` selects a supported TMS mode."""
    return tms_mode() in VALID_TMS_MODES


def graph_region_enabled() -> bool:
    """Return whether CUDA-graph capture is routed into the TMS ``graph`` region."""
    return tms_mode() == TMS_GRAPH_MODE
