"""Declarative sandbox configuration and `SandboxManager` factory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from psrl.sandbox.core import SandboxBackend
from psrl.sandbox.manager import SandboxManager


@dataclass
class SandboxManagerConfig:
    """Declarative configuration for `SandboxManager`."""

    default_backend: str = "p3b"
    backends: dict[str, Any] = field(default_factory=dict)


def build_sandbox_manager(
    config: Any,
    *,
    owner_id: str | None = None,
    extra_backends: Sequence[SandboxBackend] = (),
) -> SandboxManager:
    """Instantiate declared sandbox backends (typically `P3bBackend`) and return a `SandboxManager`."""
    import hydra
    from omegaconf import DictConfig, OmegaConf

    raw_backends = config.get("backends", None) if isinstance(config, (dict, DictConfig)) else config.backends
    if isinstance(raw_backends, DictConfig):
        raw_backends = OmegaConf.to_container(raw_backends, resolve=True)
    backend_configs = raw_backends or {}

    backends: dict[str, SandboxBackend] = {}
    for name, backend_config in backend_configs.items():
        if isinstance(backend_config, SandboxBackend):
            raise TypeError(
                f"Sandbox backend {name!r} is already instantiated. "
                "Keep sandbox configuration declarative until worker initialization."
            )
        backend = hydra.utils.instantiate(backend_config)
        if not isinstance(backend, SandboxBackend):
            raise TypeError(f"Configured sandbox backend {name!r} is not a SandboxBackend.")
        backends[name] = backend

    for backend in extra_backends:
        if backend.name in backends:
            raise ValueError(f"Sandbox backend {backend.name!r} is both configured and passed in code.")
        backends[backend.name] = backend

    default_backend = (
        config.get("default_backend", "p3b") if isinstance(config, (dict, DictConfig)) else config.default_backend
    )
    if default_backend not in backends:
        raise ValueError(f"Default sandbox backend {default_backend!r} is not configured.")

    if owner_id:
        for backend in backends.values():
            adopt_owner = getattr(backend, "adopt_owner_id", None)
            if callable(adopt_owner):
                adopt_owner(owner_id)

    return SandboxManager(backends, default_backend)
