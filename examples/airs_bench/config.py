"""
Runtime configuration for the AIRS-Bench recipe.

Mirrors the structured-config pattern used by `examples/mem_agent/config.py`, so
values can be supplied from the launch script and merged onto typed defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

DEFAULT_IMAGE = "psrl/airs-bench-agent:latest"
_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_AGENT_CONFIG = str(_THIS_DIR / "agent_config.yaml")
DEFAULT_LOOP_CONFIG = _THIS_DIR / "config" / "mlgym_agent_config.yaml"


@dataclass
class AirsBenchRuntimeConfig:
    """
    Per-episode settings owned by the AIRS-Bench recipe.

    Attributes:
        image (str): Sandbox container image.
        sandbox_cpus (float): CPU cores requested for one sandbox.
        sandbox_memory_mb (int): Memory in MiB requested for one sandbox.
        data_root (str): Root holding airs_prepared and airs_configs.
        mlgym_repo (str): Path to the read-only MLGym checkout.
        agent_config_path (str): MLGym agent config. Must pin DefaultHistoryProcessor.
        max_observation_chars (int): Head and tail budget per observation.
        episode_timeout_s (float): Wall-clock cap for one whole episode.
        per_action_timeout_s (float): Cap for one agent action. Covers MLGym's
            3600 second training_timeout.
    """

    image: str = field(default_factory=lambda: os.getenv("SANDBOX_IMAGE", DEFAULT_IMAGE))
    sandbox_cpus: float = 8.0
    sandbox_memory_mb: int = 32768
    data_root: str = field(default_factory=lambda: os.getenv("AIRS_DATA_ROOT", "examples/airs_bench/data"))
    mlgym_repo: str = field(default_factory=lambda: os.getenv("MLGYM_REPO", ""))
    agent_config_path: str = DEFAULT_AGENT_CONFIG
    max_observation_chars: int = 8000
    episode_timeout_s: float = 10800.0
    per_action_timeout_s: float = 3600.0


def build_runtime_config(value: DictConfig | dict[str, Any] | None) -> AirsBenchRuntimeConfig:
    """
    Merge YAML values onto the structured AIRS-Bench schema.

    Args:
        value (DictConfig | dict[str, Any] | None): Overrides from configuration.

    Returns:
        AirsBenchRuntimeConfig: Fully populated runtime config.
    """
    raw = OmegaConf.create(value or {})
    merged = OmegaConf.merge(OmegaConf.structured(AirsBenchRuntimeConfig), raw)
    config: AirsBenchRuntimeConfig = OmegaConf.to_object(merged)  # type: ignore[assignment]
    return config
