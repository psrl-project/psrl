"""Mini-SWE task hooks for the generic harness agent loop."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from dataclasses import asdict, dataclass

from examples.mini_swe.config import MiniSWEAgentRuntimeConfig, build_runtime_config
from examples.mini_swe.runner import (
    build_grader_sandbox_factory,
    build_grader_spec,
    build_sandbox_spec,
    grade_patch,
)
from examples.mini_swe.swebench_grader import analyze_patch_policy
from examples.mini_swe.utils.git_sanitize import ensure_git_sanitized, repository_mount_targets
from examples.mini_swe.utils.harness_task import build_harness_prompt, collect_git_patch
from examples.mini_swe.utils.integrity import scan_trajectory_integrity

from psrl.environments import Environment
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import SandboxCapacityError, SandboxSpec
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.harness import HarnessResult, HarnessRuntime, HarnessTaskContext
from psrl.workers.agent_loop.loops.harness_agent_loop import HarnessAgentLoop, HarnessGradeResult
from psrl.workers.agent_loop.loops.utils import TerminateReason, register

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


@dataclass(frozen=True)
class MiniSWEHarnessTaskState:
    """Store Mini-SWE resources and grader inputs owned by the task hook."""

    environment: Environment
    payload: dict
    grader_spec: SandboxSpec | None


@dataclass(frozen=True)
class MiniSWEHarnessArtifact:
    """Store patch and post-hoc harness integrity diagnostics."""

    patch: str
    integrity: dict


@register("mini_swe_harness")
class MiniSWEHarnessAgentLoop(HarnessAgentLoop):
    """Supply Mini-SWE environment, patch, grader, and reward hooks."""

    def __init__(self, context: AgentLoopContext, **kwargs) -> None:
        if "harness" not in kwargs:
            raise ValueError("mini-SWE harness loop requires a harness configuration.")
        super().__init__(context=context, harness=kwargs["harness"])
        runtime_kwargs = {key: kwargs[key] for key in ("sandbox_config", "agent", "model") if key in kwargs}
        self.runtime_config: MiniSWEAgentRuntimeConfig = build_runtime_config(
            runtime_kwargs,
            require_agent_templates=False,
        )
        grader_rc = self.runtime_config.sandbox_config.grader_environment.get("resource_class")
        self.create_grader_sandbox = build_grader_sandbox_factory(
            context.config.gen_actor_rollout_ref.rollout.agent.sandbox,
            str(grader_rc) if grader_rc else None,
        )

    async def prepare_harness_task(self, request: dict) -> HarnessTaskContext[MiniSWEHarnessTaskState]:
        """Prepare Mini-SWE task data without taking ownership of generic resources."""
        env_class = request.get("env_class", self.config.gen_actor_rollout_ref.rollout.agent.env.name)
        environment = Environment.get_environment(
            env_class,
            self.config,
            self.reward_manager,
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            runtime_config=self.runtime_config,
        )
        try:
            observation, _ = await environment.reset(task=request, seed=request.get("seed"))
            runtime_config = observation["runtime_config"]
            payload = self._build_task_payload(observation, runtime_config)
            sandbox_spec = build_sandbox_spec(payload, lifetime_s=self.timeouts.sandbox_lifetime_s)
            grader_spec = build_grader_spec(payload, lifetime_s=self.timeouts.sandbox_lifetime_s)
            state = MiniSWEHarnessTaskState(
                environment=environment,
                payload=payload,
                grader_spec=grader_spec,
            )
            return HarnessTaskContext(
                state=state,
                prompt=build_harness_prompt(observation.get("problem_statement", "")),
                sandbox_spec=sandbox_spec,
            )
        except BaseException:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(environment.close())
            raise

    async def prepare_harness_sandbox(
        self,
        task: HarnessTaskContext[MiniSWEHarnessTaskState],
        sandbox: SandboxHandle,
        timing: dict[str, float],
    ) -> None:
        """Drop leaked git metadata before the harness starts."""
        observation = task.state.payload["observation"]
        if self._uses_host_mounted_repository(task, observation):
            psrl_logger.debug("Skipping git sanitization for a host-mounted repository.")
            return
        swe_problem = observation.get("swe_problem", {}) or {}
        timing.update(
            await ensure_git_sanitized(
                sandbox,
                task.sandbox_spec.workdir or "/testbed",
                base_commit=str(swe_problem.get("base_commit") or "") or None,
            )
        )

    @staticmethod
    def _uses_host_mounted_repository(
        task: HarnessTaskContext[MiniSWEHarnessTaskState],
        observation: dict,
    ) -> bool:
        """Whether the task workdir aliases a host bind-mounted checkout."""
        if observation.get("repo_path") and not observation.get("use_preexisting_repo", True):
            return True
        workdir = task.sandbox_spec.workdir
        return bool(workdir) and workdir in repository_mount_targets(task.sandbox_spec.mounts)

    async def collect_harness_artifact(
        self,
        task: HarnessTaskContext[MiniSWEHarnessTaskState],
        sandbox: SandboxHandle,
        runtime: HarnessRuntime,
        harness_result: HarnessResult,
        *,
        harness_log: bytes | None = None,
    ) -> MiniSWEHarnessArtifact:
        """Capture the repository patch and scan the already-read harness tool trace."""
        swe_problem = task.state.payload["observation"].get("swe_problem", {})
        patch = await collect_git_patch(
            sandbox,
            runtime.workdir,
            base_commit=str(swe_problem.get("base_commit") or "") or None,
            staging_dir=self.harness_config.state_dir(),
        )
        integrity: dict = {
            "violated": False,
            "scannable": True,
            "reasons": [],
            "violations": [],
            "parsed_lines": 0,
            "malformed_lines": 0,
            "tool_calls": 0,
        }
        log_bytes = harness_log
        if log_bytes is None and harness_result.stdout_path:
            try:
                log_bytes = await sandbox.read_bytes(harness_result.stdout_path)
            except Exception as exc:
                integrity.update(
                    {
                        "violated": True,
                        "reasons": ["integrity_trace_unavailable"],
                        "scan_error": str(exc),
                    }
                )
                psrl_logger.warning("Could not read the harness tool trace for integrity analysis.", exc_info=True)
        if log_bytes is not None:
            trajectory_format = self.harness_config.resolved_trajectory_format()
            integrity = scan_trajectory_integrity(
                log_bytes,
                trajectory_format,
                str(swe_problem.get("repo") or ""),
            )
            if not integrity.get("scannable", True):
                psrl_logger.warning(
                    f"Harness integrity scan could not parse the {trajectory_format!r} trajectory: "
                    f"{integrity.get('scan_note', 'unknown reason')}."
                )
        return MiniSWEHarnessArtifact(patch=patch, integrity=integrity)

    async def finalize_harness_task(
        self,
        task: HarnessTaskContext[MiniSWEHarnessTaskState],
        artifact: MiniSWEHarnessArtifact,
        timing: dict[str, float],
        grading_timeout_s: float | None,
    ) -> HarnessGradeResult:
        """Grade the Mini-SWE patch and return reward metadata plus any verifier stop override."""
        grading_started = time.perf_counter()
        observation = task.state.payload["observation"]
        swe_problem = observation.get("swe_problem", {}) or {}
        terminate_override: TerminateReason | None = None

        # Only fresh-container tasks enforce the patch policy, toy tasks keep simple scoring.
        patch_policy: dict = {}
        if artifact.patch and observation.get("swe_grader") == "swebench_fresh_container":
            patch_policy = analyze_patch_policy(artifact.patch, swe_problem)
        if artifact.integrity.get("violated") or patch_policy.get("violated"):
            grader_result = self._integrity_failure_result(swe_problem, artifact.integrity, patch_policy)
        else:
            try:
                grader_result = await self._grade_patch(task, artifact.patch, grading_timeout_s)
            except SandboxCapacityError:
                terminate_override = TerminateReason.VERIFIER_ERROR
                grader_result = self._grader_unavailable_result(swe_problem)
                psrl_logger.error(
                    "Grader sandbox was never admitted for task %r, keeping the trajectory as ungraded.",
                    observation.get("swe_task_id", ""),
                )
            except TimeoutError:
                terminate_override = TerminateReason.VERIFIER_ERROR
                grader_result = self._grader_unavailable_result(swe_problem, error="grading_timeout")
                psrl_logger.error(
                    "Grading exceeded its %ss budget for task %r, keeping the trajectory as ungraded.",
                    grading_timeout_s,
                    observation.get("swe_task_id", ""),
                )
        timing["grading_s"] = time.perf_counter() - grading_started
        result = grader_result or {}
        return HarnessGradeResult(
            reward_info={
                "patch": artifact.patch or None,
                "integrity": artifact.integrity,
                "patch_policy": patch_policy,
                "alignment_failed": False,
                "alignment_failure_reason": "",
                "grader_result": result,
                "acc": float(bool(result.get("resolved", False))),
            },
            terminate_reason=terminate_override,
        )

    @staticmethod
    def _integrity_failure_result(swe_problem: dict, integrity: dict, patch_policy: dict | None = None) -> dict:
        """Return a grader-shaped failure without executing protected output."""
        policy_reasons = [f"trajectory:{reason}" for reason in integrity.get("reasons", [])]
        policy_reasons += [f"patch:{reason}" for reason in (patch_policy or {}).get("reasons", [])]
        return {
            "policy_violated": True,
            "policy_reasons": policy_reasons,
            "resolved": False,
            "apply_ok": False,
            "f2p_pass": 0,
            "f2p_total": len(swe_problem.get("FAIL_TO_PASS", [])),
            "p2p_pass": 0,
            "p2p_total": len(swe_problem.get("PASS_TO_PASS", [])),
            "timeout": False,
            "error": None,
            "elapsed_s": 0.0,
            "output_tail": "",
            "resolved_by": "integrity_blocked",
        }

    @staticmethod
    def _grader_unavailable_result(swe_problem: dict, *, error: str = "grader_capacity_timeout") -> dict:
        """Return a grader-shaped result for an episode the grader never saw."""
        return {
            "resolved": False,
            "apply_ok": False,
            "f2p_pass": 0,
            "f2p_total": len(swe_problem.get("FAIL_TO_PASS", [])),
            "p2p_pass": 0,
            "p2p_total": len(swe_problem.get("PASS_TO_PASS", [])),
            "timeout": False,
            "error": error,
            "elapsed_s": 0.0,
            "output_tail": "",
            "resolved_by": "grader_unavailable",
        }

    async def close_harness_task(self, task: HarnessTaskContext[MiniSWEHarnessTaskState]) -> None:
        """Close the Mini-SWE environment."""
        await task.state.environment.close()

    def _build_task_payload(
        self,
        observation: dict,
        runtime_config: MiniSWEAgentRuntimeConfig,
    ) -> dict:
        return {
            "observation": {key: value for key, value in observation.items() if key != "runtime_config"},
            "runtime_config": {"sandbox_config": asdict(runtime_config.sandbox_config)},
        }

    async def _grade_patch(
        self,
        task: HarnessTaskContext[MiniSWEHarnessTaskState],
        patch: str,
        grading_timeout_s: float | None,
    ) -> dict | None:
        if not patch or task.state.grader_spec is None:
            return None
        handle = await self.create_grader_sandbox(task.state.grader_spec)
        try:
            async with SyncSandboxHandle(handle) as sync_handle:
                coro = asyncio.to_thread(
                    grade_patch,
                    task.state.payload,
                    patch,
                    sync_handle,
                    grading_timeout_s=grading_timeout_s,
                )
                if grading_timeout_s is None:
                    return await coro
                return await asyncio.wait_for(coro, timeout=grading_timeout_s)
        finally:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(handle.terminate())
