"""Generic task lifecycle for sandboxed coding harness training."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from omegaconf import DictConfig

from psrl.sandbox.config import build_sandbox_factory
from psrl.sandbox.handle import SandboxHandle
from psrl.utils.common.http_utils import (
    SESSION_TURN_ACCOUNTING_KEY,
    SESSION_TURN_BUDGET_HEADER,
    RequestAbortedByGatewayError,
)
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.harness import (
    STOP_REASON_MAX_TURNS,
    Harness,
    HarnessConfig,
    HarnessEpisodeSummary,
    HarnessResult,
    HarnessRuntime,
    HarnessTaskContext,
    parse_harness_config,
    resolve_harness_class,
    runtime_mount,
)
from psrl.workers.agent_loop.loops.budget import run_with_episode_budget
from psrl.workers.agent_loop.loops.session_agent_loop import SessionAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason
from psrl.workers.gen.utils import TokenOutput, rollout_token_budget

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


@dataclass(frozen=True)
class HarnessGradeResult:
    """Explicit outcome returned by `finalize_harness_task`."""

    reward_info: dict[str, Any] = field(default_factory=dict)
    terminate_reason: TerminateReason | None = None


def _terminate_late_handle(task: asyncio.Task[SandboxHandle]) -> None:
    """Release a sandbox handle if `create_sandbox` finished after cancellation."""
    if task.cancelled():
        return
    try:
        handle = task.result()
    except Exception:
        return
    asyncio.create_task(handle.terminate())


class HarnessAgentLoop(SessionAgentLoop):
    """Run one task-scoped coding harness on a `SandboxHandle` and turn its TITO session into training data."""

    # Provisioning runs before the episode clock and grading runs under its own budget.
    episode_budget_enforced_by_loop = True

    def __init__(
        self,
        context: AgentLoopContext,
        harness: HarnessConfig | DictConfig | Mapping[str, Any],
    ) -> None:
        super().__init__(context=context)
        self.harness_config = parse_harness_config(harness)
        self._harness_cls = resolve_harness_class(self.harness_config.kind)
        self.compaction_budget: tuple[int, int] | None = None
        self._agent_timed_out = False
        self._episode_summary: HarnessEpisodeSummary | None = None

        rollout = context.config.gen_actor_rollout_ref.rollout
        agent_cfg = rollout.agent
        action = str(agent_cfg.trajectory_timeout_action).strip()
        if action not in ("discard", "keep"):
            raise ValueError(f"rollout.agent.trajectory_timeout_action must be 'discard' or 'keep', got {action!r}.")
        self.keeps_partial_on_timeout = action == "keep"

        if not rollout.multi_turn.enable:
            raise ValueError("Harness training requires rollout.multi_turn.enable=True.")
        if self.trajectory_id_strategy != "auto":
            raise ValueError(
                "Harness training requires psrl.rollout_gateway.trajectory_id_strategy=auto so TITO can assign "
                "compaction and multi-branch trajectories from its prefix tree."
            )
        if agent_cfg.traj_reward_mode != "traj":
            raise ValueError("Harness training supports only agent.traj_reward_mode=traj.")
        self.create_sandbox = build_sandbox_factory(agent_cfg.sandbox)

    @abstractmethod
    async def prepare_harness_task(self, request: dict) -> HarnessTaskContext:
        """Build task state, prompt, and sandbox specification."""

    async def prepare_harness_sandbox(
        self,
        task: HarnessTaskContext,
        sandbox: SandboxHandle,
        timing: dict[str, float],
    ) -> None:
        """Optionally initialize the acquired sandbox before the harness starts."""
        return None

    async def collect_harness_artifact(
        self,
        task: HarnessTaskContext,
        sandbox: SandboxHandle,
        runtime: HarnessRuntime,
        harness_result: HarnessResult,
        *,
        harness_log: bytes | None = None,
    ) -> Any:
        """Collect an optional task artifact before the rollout sandbox is terminated."""
        return None

    async def finalize_harness_task(
        self,
        task: HarnessTaskContext,
        artifact: Any,
        timing: dict[str, float],
        grading_timeout_s: float | None,
    ) -> HarnessGradeResult | dict[str, Any]:
        """Run optional post-episode grading and return reward metadata (and optional stop-reason override)."""
        return HarnessGradeResult()

    async def close_harness_task(self, task: HarnessTaskContext) -> None:
        """Release task-specific state after generic harness resources are cleaned up."""
        return None

    def reported_background_subagents(self) -> int | None:
        """Report live background subagents parsed from the harness CLI log, if any."""
        return self._episode_summary.background_subagents if self._episode_summary is not None else None

    def build_session_headers(self, request: dict) -> dict[str, str]:
        """Extend session creation headers with compaction and router-enforced turn budgets."""
        headers = super().build_session_headers(request)
        if self.compaction_budget is not None:
            headers["x-smg-prompt-too-long-limit"] = str(self.compaction_budget[1])
        if self.max_turns is not None and not self._harness_cls.cli_takes_turn_cap:
            headers[SESSION_TURN_BUDGET_HEADER] = str(self.max_turns)
        return headers

    def _resolve_request_settings(self, request: dict) -> None:
        rollout_config = (
            self.config.train_actor_rollout_ref.rollout
            if request.get("validate", False)
            else self.config.gen_actor_rollout_ref.rollout
        )
        configured_turns = rollout_config.multi_turn.max_turns
        self.max_turns = None if configured_turns is None or int(configured_turns) < 1 else int(configured_turns)
        self._agent_timed_out = False
        self._episode_summary = None
        context_window = rollout_config.max_model_len or rollout_token_budget(rollout_config)
        if context_window > self.rollout_budget:
            psrl_logger.warning(
                f"Harness context window ({context_window}) exceeds trainable budget ({self.rollout_budget})."
            )
        self.compaction_budget = self.harness_config.compaction.resolve(context_window)

    def should_mount_runtime(self) -> bool:
        """Whether `run()` should bind the host runtime tree into the sandbox."""
        return self._harness_cls.needs_runtime_mount

    async def run(
        self,
        request: dict,
    ) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        """Execute the generic harness lifecycle for one task."""
        self._resolve_request_settings(request)
        task: HarnessTaskContext | None = None
        session_id: str | None = None
        handle: SandboxHandle | None = None
        harness: Harness | None = None
        run_start = time.perf_counter()
        timing = {
            "prep_s": 0.0,
            "assistant_s": 0.0,
            "env_s": 0.0,
            "elapsed_s": 0.0,
            "task_prepare_s": 0.0,
            "sandbox_create_s": 0.0,
            "sandbox_init_s": 0.0,
            "harness_prepare_s": 0.0,
        }
        try:
            task = await self.prepare_harness_task(request)
            spec = replace(task.sandbox_spec, lifetime_s=self.timeouts.sandbox_lifetime_s)
            if self.should_mount_runtime():
                mount = runtime_mount(self.harness_config.kind, self.harness_config.runtime_mount)
                spec = replace(spec, mounts=(*spec.mounts, mount))
            task = replace(task, sandbox_spec=spec)
            timing["task_prepare_s"] = time.perf_counter() - run_start

            session_id = await self.create_session(request)

            sandbox_started = time.perf_counter()
            create_task = asyncio.create_task(self.create_sandbox(task.sandbox_spec))
            try:
                handle = await create_task
            except asyncio.CancelledError:
                create_task.cancel()
                create_task.add_done_callback(_terminate_late_handle)
                raise
            timing["sandbox_create_s"] = time.perf_counter() - sandbox_started

            sandbox_init_started = time.perf_counter()
            await self.prepare_harness_sandbox(task, handle, timing)
            timing["sandbox_init_s"] = time.perf_counter() - sandbox_init_started

            session_root_url = self.session_root_url(session_id, self.harness_config.callback_base_url)
            harness = self._harness_cls(self.harness_config, handle)
            harness_runtime = HarnessRuntime(
                session_id=session_id,
                session_root_url=session_root_url,
                workdir=task.sandbox_spec.workdir or "/",
                model=str(self.model_config.path),
                context_window_tokens=self.compaction_budget[0] if self.compaction_budget else None,
                compaction_token_limit=self.compaction_budget[1] if self.compaction_budget else None,
                max_turns=self.max_turns,
            )
            prepare_started = time.perf_counter()
            await harness.prepare(harness_runtime)
            timing["harness_prepare_s"] = time.perf_counter() - prepare_started
            timing["prep_s"] = time.perf_counter() - run_start

            # Episode clock starts only after sandbox and harness preparation succeed.
            prompt = self.harness_config.task_prompt(task.prompt, harness_runtime.workdir)
            harness_started = time.perf_counter()
            async with self.generation_lease(bool(request.get("validate", False))):
                if self.keeps_partial_on_timeout:
                    harness_result = await harness.run(
                        prompt, harness_runtime, deadline_s=self.timeouts.trajectory_timeout_s
                    )
                else:
                    harness_result = await run_with_episode_budget(
                        harness.run(prompt, harness_runtime),
                        self.timeouts.trajectory_timeout_s,
                    )
            timing["assistant_s"] = time.perf_counter() - harness_started
            self._agent_timed_out = harness_result.timed_out
            if self._agent_timed_out:
                psrl_logger.warning(
                    f"Harness {self.harness_config.kind!r} reached the {self.timeouts.trajectory_timeout_s}s "
                    f"episode budget for session {session_id!r}, keeping partial trajectory."
                )
            elif harness_result.exit_code != 0:
                stderr_preview = harness_result.stderr_tail.strip()[-500:] or "<empty>"
                psrl_logger.warning(
                    f"Harness {self.harness_config.kind!r} exited with code {harness_result.exit_code} "
                    f"for session {session_id!r}. stderr tail: {stderr_preview}"
                )

            # Read stdout.log once and reuse across episode summary, artifact scan, and error diagnostics.
            harness_log: bytes | None = None
            if harness_result.stdout_path:
                try:
                    harness_log = await handle.read_bytes(harness_result.stdout_path)
                except Exception:
                    psrl_logger.warning("Could not read the harness output log for episode reporting.", exc_info=True)
            self._episode_summary = harness.episode_summary(harness_log or b"")

            artifact = await self.collect_harness_artifact(
                task,
                handle,
                harness_runtime,
                harness_result,
                harness_log=harness_log,
            )
            training_data = await self.get_training_data(session_id)

            stdout_tail = (
                harness_log[-self.harness_config.output_tail_chars :].decode(errors="replace")
                if harness_log is not None
                else ""
            )
            # Fetch stderr_tail only if we are about to fail with no usable trajectory.
            has_usable_data = bool(training_data) and all(
                item["num_turns"] > 0 and bool(item["response_ids"]) for item in training_data
            )
            if not has_usable_data and not harness_result.stderr_tail and harness_result.stderr_path:
                harness_result = replace(
                    harness_result, stderr_tail=await harness.read_tail(harness_result.stderr_path)
                )

            await handle.terminate()
            handle = None
            await self.delete_session(session_id)
            session_id = None

            if not has_usable_data:
                if harness_result.aborted_by_gateway(stdout_tail):
                    raise RequestAbortedByGatewayError(
                        request_id=str(request.get("uid", "N/A")),
                        message="gateway aborted the episode's model requests during a turn",
                    )
                await self._dump_harness_training_data(
                    request,
                    training_data,
                    TerminateReason.ROLLOUT_ERROR,
                    self._build_partial_reward_info(training_data, harness_result),
                )
                raise RuntimeError(
                    f"{self.harness_config.kind} produced no usable TITO trajectory.\n"
                    f"Harness process diagnostics:\n{harness_result.diagnostic_text(stdout_tail)}"
                )

            raw_grade = await self.finalize_harness_task(task, artifact, timing, self.timeouts.grading_timeout_s)
            grade = (
                raw_grade if isinstance(raw_grade, HarnessGradeResult) else HarnessGradeResult(reward_info=raw_grade)
            )
            timing["elapsed_s"] = time.perf_counter() - run_start
            reward_info = {
                **grade.reward_info,
                **self._build_partial_reward_info(training_data, harness_result),
                "timing": timing,
                "harness_stdout_path": harness_result.stdout_path,
                "harness_stderr_path": harness_result.stderr_path,
            }
            try:
                outputs = []
                for item in training_data:
                    prompt_len = len(item["prompt_ids"])
                    if prompt_len >= self.rollout_budget:
                        raise RuntimeError(
                            f"TITO trajectory {item.get('trajectory_id', '<unknown>')} has prompt length "
                            f"{prompt_len} >= trajectory budget {self.rollout_budget}."
                        )
                    outputs.append(self.build_token_output(item))
            except Exception:
                await self._dump_harness_training_data(
                    request, training_data, TerminateReason.ROLLOUT_ERROR, reward_info
                )
                raise
            self._stamp_reward_info(outputs, training_data, reward_info)
            self.attach_tito_tree_metadata(training_data, outputs)
            output_value: TokenOutput | list[TokenOutput] = outputs[0] if len(outputs) == 1 else outputs
            primary_index = self.primary_trajectory_index(training_data)
            scored_output = await self.compute_reward_score(output_value, primary_index=primary_index, **request)
            if scored_output is None:
                return None, TerminateReason.ABORTED
            return scored_output, self.get_harness_terminate_reason(training_data, grade.terminate_reason)
        finally:
            await self._cleanup_harness_run(task, session_id, handle, harness)

    async def _cleanup_harness_run(
        self,
        task: HarnessTaskContext | None,
        session_id: str | None,
        handle: SandboxHandle | None,
        harness: Harness | None,
    ) -> None:
        async def _cleanup() -> None:
            steps = [
                ("harness abort", harness.abort() if harness is not None else None),
                ("sandbox terminate", handle.terminate() if handle is not None else None),
                ("session deletion", self.delete_session(session_id) if session_id is not None else None),
                ("task cleanup", self.close_harness_task(task) if task is not None else None),
            ]
            for name, op in steps:
                if op is None:
                    continue
                try:
                    await op
                except Exception as exc:
                    psrl_logger.warning(f"Harness cleanup operation {name!r} failed: {exc!r}.")

        cleanup_task = asyncio.create_task(_cleanup())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
            raise

    def _build_summary_text(self, out: TokenOutput, terminate_reason: TerminateReason) -> str:
        text = super()._build_summary_text(out, terminate_reason)
        info = out.agent_reward_info or {}
        compaction_window = info.get("compaction_context_window_tokens")
        compaction_limit = info.get("compaction_token_limit")
        if compaction_window is not None or compaction_limit is not None:
            text += (
                f"[Compaction] context_window_tokens: {compaction_window or 'disabled'} | "
                f"trigger_tokens: {compaction_limit or 'disabled'} | "
                f"trajectory_count: {info.get('trajectory_count', 1)}\n"
            )
        return text

    def _build_partial_reward_info(self, training_data: list[dict], harness_result: HarnessResult) -> dict:
        return {
            "num_turns": self._episode_num_turns(training_data),
            "trajectory_count": len(training_data),
            "trajectory_token_lengths": [
                len(item.get("prompt_ids", [])) + len(item.get("response_ids", [])) for item in training_data
            ],
            "compaction_context_window_tokens": self.compaction_budget[0] if self.compaction_budget else None,
            "compaction_token_limit": self.compaction_budget[1] if self.compaction_budget else None,
            "harness": self.harness_config.kind,
            "harness_exit_code": harness_result.exit_code,
            "harness_stderr_tail": harness_result.stderr_tail if harness_result.exit_code != 0 else "",
        }

    def _episode_num_turns(self, training_data: list[dict]) -> int:
        if self._episode_summary is not None and self._episode_summary.num_turns is not None:
            return int(self._episode_summary.num_turns)
        accounting = (self.session_snapshot or {}).get(SESSION_TURN_ACCOUNTING_KEY)
        if isinstance(accounting, dict) and isinstance(accounting.get("main_turns"), int):
            return int(accounting["main_turns"])
        return max((int(item.get("num_turns") or 0) for item in training_data), default=0)

    def _stamp_reward_info(
        self,
        outputs: list[TokenOutput],
        training_data: list[dict],
        reward_info: dict,
    ) -> None:
        episode_turns = self._episode_num_turns(training_data)
        for output, item in zip(outputs, training_data, strict=True):
            output.agent_reward_info = {**reward_info, "trajectory_num_turns": int(item.get("num_turns") or 0)}
            output.num_turns = episode_turns

    async def _dump_harness_training_data(
        self,
        request: dict,
        training_data: list[dict],
        terminate_reason: TerminateReason,
        reward_info: dict,
    ) -> None:
        if not training_data or not self.traj_writer.enable:
            return
        try:
            outputs = [self.build_token_output(item) for item in training_data]
            self._stamp_reward_info(outputs, training_data, reward_info)
            self.attach_tito_tree_metadata(training_data, outputs)
            output_value: TokenOutput | list[TokenOutput] = outputs[0] if len(outputs) == 1 else outputs
            await self._resolve_version_for_dump(output_value, request)
            self._attach_loop_timing(output_value)
            self._dump_trajectory_text(request, output_value, terminate_reason)
        except Exception:
            psrl_logger.warning(
                f"Failed to dump raw harness trajectory for uid={request.get('uid', 'N/A')!r}.",
                exc_info=True,
            )

    def get_harness_terminate_reason(
        self,
        training_data: list[dict],
        grade_override: TerminateReason | None = None,
    ) -> TerminateReason:
        """Map grading outcome, CLI summary, and TITO lengths to the stop reason."""
        if grade_override is not None:
            return grade_override
        if self._agent_timed_out:
            return TerminateReason.AGENT_TIMEOUT
        if self._episode_summary is not None and self._episode_summary.stop_reason == STOP_REASON_MAX_TURNS:
            return TerminateReason.MAX_TURNS_EXCEEDED
        if any(len(item["prompt_ids"]) + len(item["response_ids"]) > self.rollout_budget for item in training_data):
            return TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED
        return TerminateReason.FINISHED
