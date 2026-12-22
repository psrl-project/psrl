"""Codex CLI harness adapter and typed configuration."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from psrl.workers.agent_loop.harness.base import Harness, HarnessConfig, HarnessRuntime, executable_path

_BASE_INSTRUCTIONS_PATH = Path(__file__).parent / "assets" / "codex_base_instructions.md"

_SUPPORTED_REASONING_LEVELS = (
    ("low", "Fast responses with lighter reasoning"),
    ("medium", "Balances speed and reasoning depth for everyday tasks"),
    ("high", "Greater reasoning depth for complex problems"),
    ("xhigh", "Extra high reasoning depth for complex problems"),
    ("max", "Maximum reasoning depth for the hardest problems"),
)
_REASONING_LEVEL_NAMES = frozenset(name for name, _ in _SUPPORTED_REASONING_LEVELS)


@functools.lru_cache(maxsize=1)
def _base_instructions() -> str:
    """Return the pinned Codex stock system prompt required by its model catalog."""
    return _BASE_INSTRUCTIONS_PATH.read_text(encoding="utf-8")


@functools.lru_cache(maxsize=16)
def _build_model_catalog(
    model: str,
    effort: str,
    context_window: int | None,
    subagents_enabled: bool,
) -> bytes:
    """Build and cache the static Codex model catalog enabling freeform `apply_patch`."""
    entry: dict = {
        "slug": model,
        "display_name": model,
        "description": None,
        "default_reasoning_level": effort,
        "supported_reasoning_levels": [
            {"effort": name, "description": description} for name, description in _SUPPORTED_REASONING_LEVELS
        ],
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "additional_speed_tiers": [],
        "service_tiers": [],
        "default_service_tier": None,
        "available_access_programs": None,
        "availability_nux": None,
        "upgrade": None,
        "model_messages": {"instructions_template": _base_instructions()},
        "include_skills_usage_instructions": False,
        "include_plugin_usage_instructions": False,
        "include_apps_usage_instructions": False,
        "supports_reasoning_summary_parameter": True,
        "default_reasoning_summary": "auto",
        "support_verbosity": False,
        "default_verbosity": None,
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": "text",
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "supports_image_detail_original": False,
        "context_window": context_window,
        "max_context_window": context_window,
        "auto_compact_token_limit": None,
        "comp_hash": None,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": ["text"],
        "supports_search_tool": False,
        "supports_experimental_context": False,
        "use_responses_lite": False,
        "supports_reasoning_effort_updates": False,
        "node_repl_auto_review_required": False,
        "node_repl_disabled": False,
        "auto_review_model_override": None,
        "model_specialty": None,
        "tool_mode": None,
        "multi_agent_version": "v1" if subagents_enabled else None,
        "multi_agent_reasoning_effort": None,
    }
    return json.dumps({"models": [entry]}, ensure_ascii=False, separators=(",", ":")).encode()


@dataclass(frozen=True)
class CodexConfig(HarnessConfig):
    """Typed configuration for Codex CLI runs."""

    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reasoning_effort is not None and self.reasoning_effort not in _REASONING_LEVEL_NAMES:
            choices = ", ".join(sorted(_REASONING_LEVEL_NAMES))
            raise ValueError(f"Codex reasoning_effort {self.reasoning_effort!r} is not one of: {choices}.")


class CodexHarness(Harness):
    """Run Codex against a TITO session-scoped Responses endpoint."""

    config_cls = CodexConfig
    needs_runtime_mount = True
    cli_takes_turn_cap = False
    config: CodexConfig

    def config_dir(self) -> str:
        return str(PurePosixPath(self.config.home_dir) / ".codex")

    async def _prepare(self, runtime: HarnessRuntime) -> None:
        codex_dir = PurePosixPath(self.config_dir())
        model = self.config.model or runtime.model
        effort = self.config.reasoning_effort or "medium"

        # Codex clamps auto-compact triggers to 90% of the resolved window.
        catalog_window: int | None = runtime.context_window_tokens
        if runtime.context_window_tokens and runtime.compaction_token_limit:
            catalog_window = max(runtime.context_window_tokens, math.ceil(runtime.compaction_token_limit / 0.9))

        config_lines = [
            f"model = {json.dumps(model)}",
            'model_provider = "psrl"',
            'approval_policy = "never"',
            'sandbox_mode = "danger-full-access"',
            f"model_reasoning_effort = {json.dumps(effort)}",
            'model_reasoning_summary = "auto"',
            f"model_catalog_json = {json.dumps(str(codex_dir / 'model_catalog.json'))}",
            'web_search = "disabled"',
        ]
        if runtime.context_window_tokens and runtime.compaction_token_limit:
            config_lines.extend(
                (
                    f"model_context_window = {catalog_window}",
                    f"model_auto_compact_token_limit = {runtime.compaction_token_limit}",
                )
            )
        config_lines.extend(
            (
                "",
                "[features]",
                f"multi_agent = {'true' if self.config.subagents_enabled else 'false'}",
                "",
                "[analytics]",
                "enabled = false",
                "",
                "[feedback]",
                "enabled = false",
                "",
                "[otel]",
                'exporter = "none"',
                'trace_exporter = "none"',
                'metrics_exporter = "none"',
                "",
                "[model_providers.psrl]",
                'name = "PSRL TITO"',
                f"base_url = {json.dumps(runtime.session_root_url.rstrip('/') + '/v1')}",
                'env_key = "OPENAI_API_KEY"',
                'wire_api = "responses"',
                "requires_openai_auth = false",
                "supports_websockets = false",
                "",
            )
        )
        await self.sandbox.write_bytes(str(codex_dir / "config.toml"), "\n".join(config_lines).encode())
        await self.sandbox.write_bytes(
            str(codex_dir / "model_catalog.json"),
            _build_model_catalog(model, effort, catalog_window, self.config.subagents_enabled),
        )

    def build_command(self, prompt: str, runtime: HarnessRuntime) -> Sequence[str]:
        return (
            executable_path(self.config.runtime_mount, self.config.executable),
            "exec",
            "--skip-git-repo-check",
            "--json",
            *self.config.args,
            prompt,
        )

    def build_env(self, runtime: HarnessRuntime) -> Mapping[str, str]:
        return self.callback_no_proxy(
            runtime,
            {
                **self.inherited_proxy_env(),
                **self.config.env,
                "HOME": self.config.home_dir,
                "OPENAI_API_KEY": runtime.session_id,
                "CODEX_HOME": self.config_dir(),
            },
        )
