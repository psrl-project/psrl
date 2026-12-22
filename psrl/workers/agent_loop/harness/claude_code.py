"""Claude Code harness adapter and typed configuration."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from psrl.workers.agent_loop.harness.base import Harness, HarnessConfig, HarnessRuntime, executable_path


@dataclass(frozen=True)
class ClaudeCodeConfig(HarnessConfig):
    """Typed configuration for Claude Code CLI runs."""

    permission_mode: str | None = None
    allowed_permissions: tuple[str, ...] = ()
    system_prompt: str | None = None
    system_prompt_mode: str = "replace"
    setting_sources: str | None = None
    tools: str | None = None
    max_output_tokens: int | None = None
    thinking_enabled: bool = True
    thinking_budget_tokens: int | None = None
    reasoning_effort: str | None = None
    interleaved_thinking: bool = True
    supported_capabilities: tuple[str, ...] = ()
    disable_prompt_caching: bool = False
    disable_experimental_betas: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.system_prompt_mode not in ("append", "replace", "none"):
            raise ValueError(f"Unsupported harness system_prompt_mode {self.system_prompt_mode!r}.")
        if self.max_output_tokens is not None and self.max_output_tokens <= 0:
            raise ValueError("Harness max_output_tokens must be greater than zero when configured.")
        if self.thinking_budget_tokens is not None and self.thinking_budget_tokens <= 0:
            raise ValueError("Harness thinking_budget_tokens must be greater than zero when configured.")
        if not self.thinking_enabled and self.thinking_budget_tokens is not None:
            raise ValueError("Harness thinking_budget_tokens cannot be set when thinking is disabled.")
        if self.reasoning_effort is not None and not self.reasoning_effort.strip():
            raise ValueError("Harness reasoning_effort cannot be empty when configured.")

    @classmethod
    def _normalize_fields(cls, mapping: Mapping[str, Any]) -> dict[str, Any]:
        normalized = super()._normalize_fields(mapping)
        normalized["allowed_permissions"] = tuple(str(item) for item in normalized.get("allowed_permissions", ()))
        normalized["supported_capabilities"] = tuple(
            str(item) for item in normalized.get("supported_capabilities", ())
        )
        return normalized


class ClaudeCodeHarness(Harness):
    """Run Claude Code against a TITO session-scoped Messages endpoint."""

    config_cls = ClaudeCodeConfig
    needs_runtime_mount = True
    cli_takes_turn_cap = True
    config: ClaudeCodeConfig

    def config_dir(self) -> str:
        return str(PurePosixPath(self.config.home_dir) / ".claude")

    async def _prepare(self, runtime: HarnessRuntime) -> None:
        claude_dir = PurePosixPath(self.config_dir())
        await self.sandbox.write_bytes(
            str(PurePosixPath(self.config.home_dir) / ".claude.json"),
            json.dumps({"hasCompletedOnboarding": True}).encode(),
        )
        deny = [] if self.config.subagents_enabled else ["Agent"]
        settings_env = {
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
            "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1",
        }
        if self.config.disable_prompt_caching:
            settings_env["DISABLE_PROMPT_CACHING"] = "1"
        if not self.config.thinking_enabled:
            settings_env.update({"CLAUDE_CODE_DISABLE_THINKING": "1", "MAX_THINKING_TOKENS": "0"})
        elif self.config.thinking_budget_tokens is not None:
            settings_env["MAX_THINKING_TOKENS"] = str(self.config.thinking_budget_tokens)
        if not self.config.interleaved_thinking:
            settings_env["DISABLE_INTERLEAVED_THINKING"] = "1"
        await self.sandbox.write_bytes(
            str(claude_dir / "settings.json"),
            json.dumps(
                {
                    "autoCompactEnabled": self.config.compaction.enabled,
                    "permissions": {"allow": list(self.config.allowed_permissions), "deny": deny},
                    "env": settings_env,
                }
            ).encode(),
        )

    def build_command(self, prompt: str, runtime: HarnessRuntime) -> Sequence[str]:
        command = [
            executable_path(self.config.runtime_mount, self.config.executable),
            "-p",
            prompt,
            "--permission-mode",
            self.config.permission_mode or "default",
            "--output-format",
            "stream-json",
            "--include-hook-events",
            "--verbose",
            "--model",
            self.config.model or runtime.model,
        ]
        if self.config.system_prompt is not None and self.config.system_prompt_mode != "none":
            prompt_flag = "--append-system-prompt" if self.config.system_prompt_mode == "append" else "--system-prompt"
            command.extend((prompt_flag, self.config.system_prompt))
        if self.config.tools is not None:
            command.extend(("--tools", self.config.tools))
        if self.config.setting_sources:
            command.extend(("--setting-sources", self.config.setting_sources))
        if runtime.max_turns is not None:
            command.extend(("--max-turns", str(runtime.max_turns)))
        if self.config.reasoning_effort is not None:
            command.extend(("--effort", self.config.reasoning_effort))
        command.extend(self.config.args)
        return tuple(command)

    def build_env(self, runtime: HarnessRuntime) -> Mapping[str, str]:
        model = self.config.model or runtime.model
        env = {
            **self.inherited_proxy_env(),
            **self.config.env,
            "HOME": self.config.home_dir,
            "IS_SANDBOX": "1",
            "DISABLE_AUTOUPDATER": "1",
            "ANTHROPIC_BASE_URL": runtime.session_root_url,
            "ANTHROPIC_AUTH_TOKEN": runtime.session_id,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "DISABLE_TELEMETRY": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        }
        if self.config.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.config.max_output_tokens)
        if self.config.supported_capabilities:
            env.update(
                {
                    "ANTHROPIC_CUSTOM_MODEL_OPTION": model,
                    "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": model,
                    "ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES": ",".join(
                        self.config.supported_capabilities
                    ),
                }
            )
        if self.config.disable_prompt_caching:
            env["DISABLE_PROMPT_CACHING"] = "1"
        if self.config.disable_experimental_betas:
            env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
        if not self.config.thinking_enabled:
            env["CLAUDE_CODE_DISABLE_THINKING"] = "1"
            env["MAX_THINKING_TOKENS"] = "0"
        elif self.config.thinking_budget_tokens is not None:
            env["MAX_THINKING_TOKENS"] = str(self.config.thinking_budget_tokens)
        if not self.config.interleaved_thinking:
            env["DISABLE_INTERLEAVED_THINKING"] = "1"
        if not self.config.subagents_enabled:
            env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
        if runtime.context_window_tokens and runtime.compaction_token_limit:
            env.setdefault("CLAUDE_CODE_AUTO_COMPACT_WINDOW", str(runtime.context_window_tokens))
            env.setdefault("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", str(self.config.compaction.compact_percent))
        return self.callback_no_proxy(runtime, env)
