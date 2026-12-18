"""Select a sandbox adapter without importing SDKs during configuration."""

from dataclasses import dataclass, field
from functools import partial
from inspect import signature
from pathlib import Path
from typing import Any

from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf

from psrl.sandbox.handle import SandboxFactory, SandboxHandle

DEFAULT_SANDBOX_CONFIG = Path(__file__).resolve().parents[1] / "trainer/config/rollout/sandbox/p3b.yaml"


@dataclass
class SandboxConfig:
    """Select a handle implementation and the options for its `create` method."""

    adapter: str
    options: dict[str, Any] = field(default_factory=dict)


def build_sandbox_factory(config: SandboxConfig | DictConfig | None) -> SandboxFactory:
    """Resolve the selected service without opening a connection or acquiring a sandbox."""
    if config is None:
        raise ValueError("This agent requires a sandbox adapter in rollout.agent.sandbox.")
    adapter = get_class(config.adapter)
    if not issubclass(adapter, SandboxHandle):
        raise TypeError(f"Configured sandbox adapter {config.adapter!r} must implement SandboxHandle.")
    options = config.get("options", {}) if isinstance(config, DictConfig) else config.options
    if isinstance(options, DictConfig):
        options = OmegaConf.to_container(options, resolve=True, throw_on_missing=True)
    if not isinstance(options, dict):
        raise TypeError("Sandbox adapter options must be a mapping of service options.")
    # Validate service options before the first episode supplies its spec.
    signature(adapter.create).bind(None, **options)
    return partial(adapter.create, **options)
