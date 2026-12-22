"""Sandboxed coding-harness adapters and typed configuration registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from omegaconf import DictConfig, OmegaConf

from psrl.sandbox.handle import SandboxHandle
from psrl.workers.agent_loop.harness.base import (
    EXIT_TIME_BUDGET_EXCEEDED,
    RUNTIME_ROOT_ENV,
    Harness,
    HarnessCompactionConfig,
    HarnessConfig,
    HarnessResult,
    HarnessRuntime,
    HarnessTaskContext,
    executable_path,
    host_runtime_dir,
    runtime_mount,
)
from psrl.workers.agent_loop.harness.claude_code import ClaudeCodeConfig, ClaudeCodeHarness
from psrl.workers.agent_loop.harness.codex import CodexConfig, CodexHarness
from psrl.workers.agent_loop.harness.command import CommandConfig, CommandHarness
from psrl.workers.agent_loop.harness.episode import (
    CLAUDE_CODE_STREAM_JSON,
    CODEX_JSONL,
    STOP_REASON_MAX_TURNS,
    HarnessEpisodeSummary,
    episode_summary,
)

_HARNESS_CLASSES: dict[str, type[Harness]] = {
    "claude_code": ClaudeCodeHarness,
    "codex": CodexHarness,
    "command": CommandHarness,
}


def register_harness(kind: str) -> Callable[[type[Harness]], type[Harness]]:
    """Register a custom harness adapter class without modifying `HarnessAgentLoop`."""
    if not kind:
        raise ValueError("Harness kind cannot be empty.")

    def decorator(harness_cls: type[Harness]) -> type[Harness]:
        if kind in _HARNESS_CLASSES:
            raise ValueError(f"Harness kind {kind!r} is already registered.")
        _HARNESS_CLASSES[kind] = harness_cls
        return harness_cls

    return decorator


def resolve_harness_class(kind: str) -> type[Harness]:
    """Return the registered `Harness` subclass for `kind`."""
    try:
        return _HARNESS_CLASSES[kind]
    except KeyError as exc:
        choices = ", ".join(sorted(_HARNESS_CLASSES))
        raise ValueError(f"Unknown harness kind {kind!r}, expected one of: {choices}.") from exc


def parse_harness_config(value: HarnessConfig | DictConfig | Mapping[str, Any]) -> HarnessConfig:
    """Resolve a flat Hydra mapping into the adapter's typed `HarnessConfig` subclass."""
    if isinstance(value, HarnessConfig):
        return value
    raw = OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig) else dict(value)
    if not isinstance(raw, Mapping) or not raw.get("kind"):
        raise ValueError("Harness configuration must be a mapping with a non-empty 'kind'.")
    harness_cls = resolve_harness_class(str(raw["kind"]))
    return harness_cls.config_cls.from_mapping(raw)


def create_harness(config: HarnessConfig, sandbox: SandboxHandle) -> Harness:
    """Create a fresh task-owned harness adapter."""
    return resolve_harness_class(config.kind)(config, sandbox)


__all__ = [
    "CLAUDE_CODE_STREAM_JSON",
    "CODEX_JSONL",
    "EXIT_TIME_BUDGET_EXCEEDED",
    "RUNTIME_ROOT_ENV",
    "STOP_REASON_MAX_TURNS",
    "ClaudeCodeConfig",
    "ClaudeCodeHarness",
    "CodexConfig",
    "CodexHarness",
    "CommandConfig",
    "CommandHarness",
    "Harness",
    "HarnessCompactionConfig",
    "HarnessConfig",
    "HarnessEpisodeSummary",
    "HarnessResult",
    "HarnessRuntime",
    "HarnessTaskContext",
    "create_harness",
    "episode_summary",
    "executable_path",
    "host_runtime_dir",
    "parse_harness_config",
    "register_harness",
    "resolve_harness_class",
    "runtime_mount",
]
