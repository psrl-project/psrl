import asyncio
import concurrent.futures
import contextlib
import logging
import os
import threading
import time
from dataclasses import asdict

from examples.mini_swe.config import MiniSWEAgentRuntimeConfig, build_runtime_config
from examples.mini_swe.runner import (
    build_grader_sandbox_factory,
    build_grader_spec,
    build_sandbox_spec,
    grade_patch,
    run_agent,
)

from psrl.environments import Environment
from psrl.sandbox.config import build_sandbox_factory
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import SandboxCapacityError
from psrl.workers.agent_loop.agent_data import AgentData, MiniSWEAgentData
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.loops.session_agent_loop import SessionAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason, register
from psrl.workers.gen.utils import TokenOutput

psrl_logger = logging.getLogger(__name__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

_RUNNER_THREAD_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(os.getenv("MINI_SWE_RUNNER_THREADS", "128")),
    thread_name_prefix="mini-swe-runner",
)


@register("mini_swe_agent")
class MiniSWEAgentLoopV1(SessionAgentLoop):
    """Dispatch mini-SWE-agent as a black box on a `SandboxHandle` and collect its TITO trajectory."""

    def __init__(
        self,
        context: AgentLoopContext,
        **kwargs,
    ):
        super().__init__(context=context)
        runtime_kwargs = {key: kwargs[key] for key in ("sandbox_config", "agent", "model") if key in kwargs}
        self.runtime_config: MiniSWEAgentRuntimeConfig = build_runtime_config(runtime_kwargs)
        multi_turn = context.config.gen_actor_rollout_ref.rollout.multi_turn
        if not getattr(multi_turn, "enable", False):
            raise ValueError("mini-SWE-agent v1 requires rollout.multi_turn.enable=True.")
        if context.config.gen_actor_rollout_ref.rollout.agent.traj_reward_mode != "traj":
            raise ValueError("mini-SWE-agent v1 supports only agent.traj_reward_mode=traj.")
        sandbox_cfg = context.config.gen_actor_rollout_ref.rollout.agent.sandbox
        self.create_sandbox = build_sandbox_factory(sandbox_cfg)
        grader_rc = self.runtime_config.sandbox_config.grader_environment.get("resource_class")
        self.create_grader_sandbox = build_grader_sandbox_factory(
            sandbox_cfg,
            str(grader_rc) if grader_rc else None,
        )

    async def _run_agent(
        self,
        request: dict,
        observation: dict,
        runtime_config: MiniSWEAgentRuntimeConfig,
        session_id: str,
    ) -> dict:
        runner_observation = {key: value for key, value in observation.items() if key != "runtime_config"}
        payload = {
            "base_url": self.session_api_url(session_id),
            "model": f"openai/{self.model_config.path}",
            "sampling_params": self.get_session_sampling_params(request),
            "task": observation.get("problem_statement", ""),
            "observation": runner_observation,
            "runtime_config": asdict(runtime_config),
            "max_turns": self.max_turns,
            "trajectory_id_strategy": self.trajectory_id_strategy,
            "actor_id": os.getenv("PSRL_ACTOR_ID", ""),
        }
        rollout_spec = build_sandbox_spec(payload, lifetime_s=self.timeouts.sandbox_lifetime_s)
        cancel_event = threading.Event()
        handle = await self.create_sandbox(rollout_spec)
        try:
            async with SyncSandboxHandle(handle) as sync_handle:
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    _RUNNER_THREAD_POOL,
                    lambda: run_agent(payload, sync_handle, cancel_event=cancel_event),
                )
        except BaseException:
            cancel_event.set()
            raise
        finally:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(handle.terminate())

        patch = result.get("submission", "") or ""
        grader_spec = build_grader_spec(payload, lifetime_s=self.timeouts.sandbox_lifetime_s)
        grader_result = None
        if patch and grader_spec is not None:
            grade_start = time.perf_counter()
            grader_handle = None
            try:
                grader_handle = await self.create_grader_sandbox(grader_spec)
                async with SyncSandboxHandle(grader_handle) as sync_grader:
                    coro = asyncio.to_thread(
                        grade_patch,
                        payload,
                        patch,
                        sync_grader,
                        grading_timeout_s=self.timeouts.grading_timeout_s,
                    )
                    grader_result = (
                        await coro
                        if self.timeouts.grading_timeout_s is None
                        else await asyncio.wait_for(coro, timeout=self.timeouts.grading_timeout_s)
                    )
            except (SandboxCapacityError, TimeoutError):
                result["verifier_error"] = True
            finally:
                if grader_handle is not None:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await asyncio.shield(grader_handle.terminate())
            result["timing"]["grading_s"] = time.perf_counter() - grade_start
        result["grader_result"] = grader_result
        return result

    async def run(
        self,
        request: dict,
    ) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        env_class = request.get("env_class", self.config.gen_actor_rollout_ref.rollout.agent.env.name)
        data_class = request.get("data_class", self.config.gen_actor_rollout_ref.rollout.agent.data.name)
        env = Environment.get_environment(
            env_class,
            self.config,
            self.reward_manager,
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            runtime_config=self.runtime_config,
        )
        agent_data = AgentData.get_agent_data(data_class, self.config, self.reward_manager, env)
        if not isinstance(agent_data, MiniSWEAgentData):
            raise TypeError(f"mini-SWE-agent v1 requires MiniSWEAgentData, got {type(agent_data).__name__}.")
        agent_data.reset()
        observation, _ = await env.reset(task=request, seed=request.get("seed"))
        agent_data.init_trajectory(request)

        session_id: str | None = None
        try:
            runtime_config = observation["runtime_config"]
            session_id = await self.create_session(request)
            try:
                async with self.generation_lease(bool(request.get("validate", False))):
                    result = await self._run_agent(request, observation, runtime_config, session_id)
            except asyncio.TimeoutError:
                return None, TerminateReason.TRAJECTORY_TIMEOUT
            if result.get("exit_status") == "error":
                psrl_logger.error("mini-SWE-agent runner failed: %s.", result.get("error", "unknown error"))
                return None, TerminateReason.ROLLOUT_ERROR

            # Completed turns remain valid training data after a context overflow.
            context_exceeded = result.get("exit_status") == "context_exceeded"

            training_data = await self.get_primary_training_data(session_id)
            if training_data["num_turns"] == 0:
                return None, TerminateReason.UNKNOWN
            self.attach_training_data(agent_data, training_data, update_turn_counts=True)
            agent_data.set_patch(result.get("submission") or None)
            if result.get("timing") is not None:
                agent_data.set_timing(result["timing"])
            if result.get("grader_result") is not None:
                agent_data.set_grader_result(result["grader_result"])

            terminate_reason = TerminateReason.FINISHED
            if result.get("verifier_error"):
                terminate_reason = TerminateReason.VERIFIER_ERROR
            elif context_exceeded or len(training_data["response_ids"]) >= int(self.rollout_config.response_length):
                terminate_reason = TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED
            elif training_data["num_turns"] >= self.max_turns:
                terminate_reason = TerminateReason.MAX_TURNS_EXCEEDED
            finalized = await agent_data.finalize_output()
            return (finalized, terminate_reason) if finalized is not None else (None, TerminateReason.ABORTED)
        finally:
            try:
                await env.close()
            finally:
                if session_id is not None:
                    await self.delete_session(session_id)
