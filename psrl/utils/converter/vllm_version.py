"""
Compatibility helpers for launching the vLLM native LoadPlan API.

The get_dest converter requires the Direct Reload API introduced in vLLM 0.34.
Older vLLM installations keep the legacy PSRL weight layout path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import metadata

WEIGHT_BACKEND_ENV = "PSRL_VLLM_WEIGHT_BACKEND"
WEIGHT_BACKEND_LEGACY = "legacy"
WEIGHT_BACKEND_GET_DEST = "get_dest"
_SUPPORTED_WEIGHT_BACKENDS = (WEIGHT_BACKEND_LEGACY, WEIGHT_BACKEND_GET_DEST)


def select_vllm_weight_backend(override: str | None = None) -> str:
    """Resolve the explicitly selected vLLM weight conversion backend."""
    value = override if override is not None else os.environ.get(WEIGHT_BACKEND_ENV, WEIGHT_BACKEND_LEGACY)
    normalized = str(value).strip().lower()
    if normalized not in _SUPPORTED_WEIGHT_BACKENDS:
        raise ValueError(
            f"Unsupported {WEIGHT_BACKEND_ENV}={value!r}. Expected one of {_SUPPORTED_WEIGHT_BACKENDS!r}."
        )
    return normalized


@dataclass(frozen=True)
class LoadPlanAPI:
    """Callable surface of the vLLM native Direct Reload API."""

    plan_loads: object
    start_reload: object
    finish_reload: object
    check_plannable: object
    mark_loaded: object
    direct_reload_active: object
    reloads_directly: object
    param_meta: object


def installed_vllm_version() -> str:
    """Return the installed vLLM distribution version."""
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return "unknown"


def load_plan_api_available() -> bool:
    """Return whether the installed vLLM exposes the native LoadPlan API."""
    try:
        _import_reload_modules()
    except (ImportError, AttributeError):
        return False
    return True


def _import_reload_modules():
    from vllm.distributed.weight_transfer.base import ParamMeta
    from vllm.model_executor.model_loader import reload
    from vllm.model_executor.model_loader.reload.direct import (
        direct_reload_active,
        mark_loaded,
        reloads_directly,
    )

    return reload, direct_reload_active, mark_loaded, reloads_directly, ParamMeta


def require_load_plan_api() -> LoadPlanAPI:
    """Return the native LoadPlan callables or raise an actionable error."""
    try:
        reload_module, direct_reload_active, mark_loaded, reloads_directly, param_meta = _import_reload_modules()
    except (ImportError, AttributeError) as error:
        version = installed_vllm_version()
        raise RuntimeError(
            "The get_dest weight backend requires vLLM v0.34.1rc0 or a compatible build "
            f"with vllm.model_executor.model_loader.reload.plan. Found vllm=={version!r}."
        ) from error

    plan_module = reload_module.plan
    missing = [
        name
        for name, owner in (
            ("plan_loads", plan_module),
            ("check_plannable", plan_module),
            ("start_reload", reload_module),
            ("finish_reload", reload_module),
        )
        if not hasattr(owner, name)
    ]
    if missing:
        version = installed_vllm_version()
        raise RuntimeError(f"vLLM {version!r} is missing native Direct Reload symbols: {missing!r}.")

    return LoadPlanAPI(
        plan_loads=plan_module.plan_loads,
        start_reload=reload_module.start_reload,
        finish_reload=reload_module.finish_reload,
        check_plannable=plan_module.check_plannable,
        mark_loaded=mark_loaded,
        direct_reload_active=direct_reload_active,
        reloads_directly=reloads_directly,
        param_meta=param_meta,
    )
