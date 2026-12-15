"""Generic task lifecycle for sandboxed coding harness training."""

import asyncio
import contextlib
import logging
import os
import time
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from omegaconf import DictConfig

from psrl.sandbox import SandboxFeature, SandboxLease, SandboxSession, SnapshotKind, SnapshotRef, SyncSandboxManager
from psrl.utils.common.http_utils import (
    SESSION_TURN_ACCOUNTING_KEY,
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
    clean_snapshot_compatible,
    create_harness,
    runtime_mount_spec,
)
from psrl.workers.agent_loop.loops.session_agent_loop import SessionAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason
from psrl.workers.gen.utils import TokenOutput, rollout_token_budget

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


def _raise_if_episode_is_over(lease: SandboxLease | None) -> None:
    """Raise `CancelledError` if this task is cancelling or its sandbox lease was released externally."""
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    if task is not None and task.cancelling() > 0:
        raise asyncio.CancelledError
    if lease is not None and lease.released:
        psrl_logger.warning(
            "Sandbox lease for %s was released externally, ending the episode as cancelled.",
            lease.ref,
        )
        raise asyncio.CancelledError


def _swallow_task_result(task: asyncio.Task) -> None:
    with contextlib.suppress(asyncio.CancelledError, Exception):
        task.result()


class HarnessAgentLoop(SessionAgentLoop):
    """Run one task-scoped coding harness and convert its TITO session into training data."""

    episode_starts_after_provisioning = True
    keeps_partial_on_timeout = False
    _agent_timed_out = False

    def __init__(
        self,
        context: AgentLoopContext,
        harness: HarnessConfig | DictConfig | Mapping[str, Any],
    ) -> None:
        super().__init__(context=context)
        self.harness_config = HarnessConfig.from_value(harness)
        self.compaction_budget: tuple[int, int] | None = None
        self.prompt_too_long_limit: int | None = None
        self.grader_unavailable = False
        self.grader_capacity_timeout = False
        self._agent_timed_out = False
        self._episode_summary: HarnessEpisodeSummary | None = None

        agent_cfg = context.config.gen_actor_rollout_ref.rollout.agent
        action = str(getattr(agent_cfg, "trajectory_timeout_action", "discard") or "discard").strip()
        if action not in ("discard", "keep"):
            raise ValueError(f"rollout.agent.trajectory_timeout_action must be 'discard' or 'keep', got {action!r}.")
        self.keeps_partial_on_timeout = action == "keep"
        self.episode_budget_enforced_by_loop = self.keeps_partial_on_timeout

        multi_turn = context.config.gen_actor_rollout_ref.rollout.multi_turn
        if not getattr(multi_turn, "enable", False):
            raise ValueError("Harness training requires rollout.multi_turn.enable=True.")
        if self.trajectory_id_strategy != "auto":
            raise ValueError(
                "Harness training requires psrl.rollout_gateway.trajectory_id_strategy=auto so TITO can assign "
                "compaction and multi-branch trajectories from its prefix tree."
            )
        if agent_cfg.traj_reward_mode != "traj":
            raise ValueError("Harness training supports only agent.traj_reward_mode=traj.")

    @abstractmethod
    async def prepare_harness_task(self, request: dict) -> HarnessTaskContext:
        """Build task state, prompt, and sandbox specifications."""

    async def prepare_harness_sandbox(
        self,
        task: HarnessTaskContext,
        session: SandboxSession,
        timing: dict[str, float],
    ) -> None:
        """Optionally initialize the acquired sandbox after clean snapshot and before harness start."""
        return None

    async def collect_harness_artifact(
        self,
        task: HarnessTaskContext,
        sandbox: SandboxSession,
        runtime: HarnessRuntime,
        harness_result: HarnessResult,
        *,
        harness_log: bytes | None = None,
    ) -> Any:
        """Collect an optional task artifact before the agent sandbox is released."""
        return None

    async def finalize_harness_task(
        self,
        task: HarnessTaskContext,
        artifact: Any,
        clean_snapshot: SnapshotRef | None,
        timing: dict[str, float],
        grading_timeout_s: float | None,
    ) -> dict:
        """Run optional post-episode grading and return task-specific reward metadata."""
        return {}

    async def close_harness_task(self, task: HarnessTaskContext) -> None:
        """Release task-specific state after generic harness resources are cleaned up."""
        return None

    async def _run_sync_sandbox_operation(
        self,
        backend: str | None,
        operation: Callable[[SyncSandboxManager], Any],
        timeout_s: float | None = None,
    ) -> Any:
        """Run blocking sandbox code in a worker thread with cancellation- and timeout-safe lease cleanup."""
        sync_sandbox = self.sandbox_manager.sync(backend=backend)
        operation_task = asyncio.create_task(asyncio.to_thread(operation, sync_sandbox))
        try:
            if timeout_s is None:
                return await asyncio.shield(operation_task)
            return await asyncio.wait_for(asyncio.shield(operation_task), timeout=timeout_s)
        except asyncio.TimeoutError:
            await sync_sandbox.aclose()
            operation_task.add_done_callback(_swallow_task_result)
            raise
        except asyncio.CancelledError:
            await sync_sandbox.aclose()
            with contextlib.suppress(Exception):
                await asyncio.shield(operation_task)
            raise
        finally:
            await sync_sandbox.aclose()

    def attach_runtime_mount(self, task: HarnessTaskContext) -> HarnessTaskContext:
        """Bind this harness's read-only runtime tree into the rollout sandbox."""
        mount = runtime_mount_spec(self.harness_config.kind, self.harness_config.runtime_mount)
        spec = replace(task.sandbox_spec, mounts=(*task.sandbox_spec.mounts, mount))
        return replace(task, sandbox_spec=spec, runtime_mount_target=mount.target)

    def apply_sandbox_lifetime(self, task: HarnessTaskContext) -> HarnessTaskContext:
        """Propagate the rollout's total sandbox lifetime onto rollout and grader specs."""
        lifetime = self.timeouts.sandbox_lifetime_s
        rollout = replace(task.sandbox_spec, lifetime_timeout_s=lifetime)
        grader = (
            replace(task.clean_sandbox_spec, lifetime_timeout_s=lifetime)
            if task.clean_sandbox_spec is not None
            else None
        )
        return replace(task, sandbox_spec=rollout, clean_sandbox_spec=grader)

    def resolve_request_settings(self, request: dict) -> None:
        """Resolve per-request turn budget and context compaction settings."""
        rollout_config = (
            self.config.train_actor_rollout_ref.rollout
            if request.get("validate", False)
            else self.config.gen_actor_rollout_ref.rollout
        )
        configured_turns = rollout_config.multi_turn.max_turns
        self.max_turns = None if configured_turns is None or int(configured_turns) < 1 else int(configured_turns)
        self._agent_timed_out = False
        context_window = rollout_config.max_model_len or rollout_token_budget(rollout_config)
        if context_window > self.rollout_budget:
            psrl_logger.warning(
                f"Harness context window ({context_window}) exceeds trainable budget ({self.rollout_budget})."
            )
        self.compaction_budget = self.harness_config.compaction.resolve(context_window)
        self.prompt_too_long_limit = self.compaction_budget[1] if self.compaction_budget else None

    def session_turn_budget(self) -> int | None:
        """Declare the turn cap to SessionRouter when this harness CLI takes none."""
        if self.max_turns is None or self.harness_config.cli_takes_turn_cap:
            return None
        return self.max_turns

    async def run(
        self,
        request: dict,
    ) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        """Execute the generic harness lifecycle for one task."""
        self.resolve_request_settings(request)
        task: HarnessTaskContext | None = None
        session_id: str | None = None
        lease: SandboxLease | None = None
        harness: Harness | None = None
        clean_snapshot: SnapshotRef | None = None
        prepare_tasks: list[asyncio.Task[None]] = []
        run_start = time.perf_counter()
        timing = {
            "prep_s": 0.0,
            "assistant_s": 0.0,
            "env_s": 0.0,
            "elapsed_s": 0.0,
            "task_prepare_s": 0.0,
            "sandbox_create_s": 0.0,
            "snapshot_s": 0.0,
            "sandbox_init_s": 0.0,
            "harness_prepare_s": 0.0,
        }
        try:
            task = await self.prepare_harness_task(request)
            task = self.attach_runtime_mount(task)
            task = self.apply_sandbox_lifetime(task)
            timing["task_prepare_s"] = time.perf_counter() - run_start

            prepare_tasks.append(
                asyncio.create_task(self.sandbox_manager.prepare(task.sandbox_spec, backend=task.backend))
            )
            if task.clean_sandbox_spec is not None:
                prepare_tasks.append(
                    asyncio.create_task(self.sandbox_manager.prepare(task.clean_sandbox_spec, backend=task.backend))
                )
            session_id = await self.create_session(request)
            await prepare_tasks[0]

            sandbox_started = time.perf_counter()
            acquire_task = asyncio.create_task(self.sandbox_manager.acquire(task.sandbox_spec, backend=task.backend))
            try:
                lease = await asyncio.shield(acquire_task)
            except asyncio.CancelledError:
                lease = await acquire_task
                raise
            timing["sandbox_create_s"] = time.perf_counter() - sandbox_started

            snapshot_started = time.perf_counter()
            clean_snapshot = await self._try_snapshot_clean_sandbox(task, lease)
            timing["snapshot_s"] = time.perf_counter() - snapshot_started

            sandbox_init_started = time.perf_counter()
            await self.prepare_harness_sandbox(task, lease.session, timing)
            timing["sandbox_init_s"] = time.perf_counter() - sandbox_init_started

            session_root_url = lease.session.resolve_callback_url(
                self.session_root_url(session_id, self.harness_config.callback_base_url)
            )
            harness = create_harness(self.harness_config, lease.session)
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

            # Provisioning is done: arm the episode clock before running the CLI.
            self.arm_episode_budget()
            agent_deadline_s = self.episode_budget.remaining_s() if self.keeps_partial_on_timeout else None
            harness_started = time.perf_counter()
            try:
                harness_result = await harness.run(
                    self.harness_config.task_prompt(task.prompt, harness_runtime.workdir),
                    harness_runtime,
                    deadline_s=agent_deadline_s,
                )
            except TimeoutError as downstream:
                self._record_error(downstream)
                psrl_logger.error(
                    "Harness %s hit a downstream timeout for session %s: %r.",
                    self.harness_config.kind,
                    session_id,
                    downstream,
                )
                return None, TerminateReason.DOWNSTREAM_TIMEOUT
            timing["assistant_s"] = time.perf_counter() - harness_started
            self._agent_timed_out = harness_result.timed_out
            if self._agent_timed_out:
                psrl_logger.warning(
                    "Harness %s reached the %.0fs episode budget for session %s, keeping partial trajectory.",
                    self.harness_config.kind,
                    self.episode_budget.total_s,
                    session_id,
                )
            elif harness_result.exit_code != 0:
                psrl_logger.warning(
                    "Harness %s exited with code %s for session %s. stderr tail: %s",
                    self.harness_config.kind,
                    harness_result.exit_code,
                    session_id,
                    (harness_result.stderr_tail or "").strip()[-500:] or "<empty>",
                )

            _raise_if_episode_is_over(lease)

            harness_log = await self._read_harness_log(lease.session, harness_result)
            self._episode_summary = harness.episode_summary(harness_log or b"")

            artifact = await self.collect_harness_artifact(
                task,
                lease.session,
                harness_runtime,
                harness_result,
                harness_log=harness_log,
            )
            await self._capture_resource_metrics(task, lease, timing)
            training_data = await self.get_training_data(session_id)

            await lease.release()
            lease = None
            await self.delete_session(session_id)
            session_id = None
            self.episode_budget.release()

            if not training_data or any(item["num_turns"] <= 0 or not item["response_ids"] for item in training_data):
                harness_result = await harness.collect_diagnostics(harness_result)
                if harness_result.aborted_by_gateway():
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
                    f"Harness process diagnostics:\n{harness_result.diagnostic_text()}"
                )

            for result in await asyncio.gather(*prepare_tasks, return_exceptions=True):
                if isinstance(result, Exception):
                    psrl_logger.warning(f"Sandbox artifact preparation failed: {result!r}.")

            task_reward_info = await self.finalize_harness_task(
                task,
                artifact,
                clean_snapshot,
                timing,
                self.timeouts.grading_timeout_s,
            )
            timing["elapsed_s"] = time.perf_counter() - run_start
            reward_info = {
                **task_reward_info,
                **self._build_partial_reward_info(training_data, harness_result),
                "timing": timing,
                "harness_stdout_path": harness_result.stdout_path,
                "harness_stderr_path": harness_result.stderr_path,
            }
            try:
                outputs = [self._build_capped_output(item) for item in training_data]
            except Exception:
                await self._dump_harness_training_data(
                    request, training_data, TerminateReason.ROLLOUT_ERROR, reward_info
                )
                raise
            self._stamp_reward_info(outputs, training_data, reward_info)
            self.attach_tito_tree_metadata(training_data, outputs)
            output_value: TokenOutput | list[TokenOutput] = outputs[0] if len(outputs) == 1 else outputs
            primary_index = next((i for i, item in enumerate(training_data) if item.get("session_primary")), None)
            scored_output = await self.compute_reward_score(output_value, primary_index=primary_index, **request)
            if scored_output is None:
                return None, TerminateReason.ABORTED
            return scored_output, self.get_harness_terminate_reason(training_data)
        finally:
            for prepare_task in prepare_tasks:
                prepare_task.cancel()
            await asyncio.gather(*prepare_tasks, return_exceptions=True)
            await self._cleanup_harness_run(task, session_id, lease, harness, clean_snapshot)

    @staticmethod
    async def _read_harness_log(sandbox: SandboxSession, harness_result: HarnessResult) -> bytes | None:
        if not harness_result.stdout_path:
            return None
        try:
            return await sandbox.read_bytes(harness_result.stdout_path)
        except Exception:
            psrl_logger.warning("Could not read the harness output log for episode reporting.", exc_info=True)
            return None

    async def _try_snapshot_clean_sandbox(
        self,
        task: HarnessTaskContext,
        lease: SandboxLease,
    ) -> SnapshotRef | None:
        caps = lease.session.capabilities
        if not (caps.supports(SandboxFeature.FULL_STATE_SNAPSHOT) and caps.supports(SandboxFeature.RESTORE)):
            return None
        if not clean_snapshot_compatible(task, SnapshotKind.FULL_STATE):
            return None
        try:
            return await self.sandbox_manager.checkpoint(
                lease.session, SnapshotKind.FULL_STATE, task.sandbox_spec.state_policy
            )
        except Exception:
            psrl_logger.warning(
                "Could not create clean-sandbox snapshot, falling back to fresh sandbox.", exc_info=True
            )
            return None

    async def _cleanup_harness_run(
        self,
        task: HarnessTaskContext | None,
        session_id: str | None,
        lease: SandboxLease | None,
        harness: Harness | None,
        clean_snapshot: SnapshotRef | None,
    ) -> None:
        async def _cleanup() -> None:
            steps = [
                ("harness abort", harness.abort() if harness is not None else None),
                ("sandbox release", lease.release() if lease is not None else None),
                ("session deletion", self.delete_session(session_id) if session_id is not None else None),
                (
                    "clean snapshot deletion",
                    self.sandbox_manager.delete_snapshot(clean_snapshot) if clean_snapshot is not None else None,
                ),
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

    @staticmethod
    async def _capture_resource_metrics(
        task: HarnessTaskContext,
        lease: SandboxLease,
        timing: dict[str, float],
    ) -> None:
        if not task.collect_resource_metrics:
            return
        try:
            usage = await lease.session.stats()
            timing["sandbox_memory_mib"] = usage.memory_bytes / (1024 * 1024)
            timing["sandbox_peak_memory_mib"] = usage.peak_memory_bytes / (1024 * 1024)
            timing["sandbox_cpu_total_s"] = usage.cpu_total_ns / 1_000_000_000
        except Exception:
            psrl_logger.warning("Could not collect harness sandbox resource metrics.", exc_info=True)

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
        snapshot = self.session_snapshot
        accounting = snapshot.get(SESSION_TURN_ACCOUNTING_KEY) if isinstance(snapshot, dict) else None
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
        for output, item in zip(outputs, training_data):
            output.agent_reward_info = {**reward_info, "trajectory_num_turns": int(item.get("num_turns") or 0)}
            output.num_turns = episode_turns

    async def _dump_harness_training_data(
        self,
        request: dict,
        training_data: list[dict],
        terminate_reason: TerminateReason,
        reward_info: dict,
    ) -> None:
        if not training_data or not getattr(self, "traj_writer", None) or not self.traj_writer.enable:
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
                "Failed to dump raw harness trajectory for uid=%s.", request.get("uid", "N/A"), exc_info=True
            )

    def _build_capped_output(self, training_data: dict) -> TokenOutput:
        prompt_len = len(training_data["prompt_ids"])
        if prompt_len >= self.rollout_budget:
            raise RuntimeError(
                f"TITO trajectory {training_data.get('trajectory_id', '<unknown>')} has prompt length "
                f"{prompt_len} >= trajectory budget {self.rollout_budget}. Increase "
                "rollout.prompt_length + rollout.response_length or reduce the harness prompt."
            )
        return self.build_token_output(training_data)

    def get_harness_terminate_reason(self, training_data: list[dict]) -> TerminateReason:
        """Map captured TITO data and CLI summary to the framework's stop reason."""
        if self.grader_capacity_timeout:
            return TerminateReason.GRADER_CAPACITY_TIMEOUT
        if self.grader_unavailable:
            return TerminateReason.VERIFIER_ERROR
        if self._agent_timed_out:
            return TerminateReason.AGENT_TIMEOUT
        if self._episode_summary is not None and self._episode_summary.stop_reason == STOP_REASON_MAX_TURNS:
            return TerminateReason.MAX_TURNS_EXCEEDED
        if any(len(item["prompt_ids"]) + len(item["response_ids"]) > self.rollout_budget for item in training_data):
            return TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED
        return TerminateReason.FINISHED
