"""
Run MLGym against AIRS-Bench tasks with one sandbox and TITO session per attempt.

MLGym's agent drives the episode over a session-scoped OpenAI-compatible URL, so
TITO records every turn's tokens and logprobs server side. The agent loop
coordinates sandbox startup and turns the graded outcome into reward inputs.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import time
from typing import Any

from examples.airs_bench.config import AirsBenchRuntimeConfig, build_runtime_config
from examples.airs_bench.runner import MLGymEpisode

from psrl.environments import Environment
from psrl.environments.mlgym_env import build_sandbox_spec
from psrl.sandbox.config import build_sandbox_factory
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import SandboxError, SandboxSpec
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.loops.session_agent_loop import SessionAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason, register
from psrl.workers.gen.utils import TokenOutput

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

_RUNNER_THREAD_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(os.getenv("AIRS_BENCH_RUNNER_THREADS", "64")),
    thread_name_prefix="airs-bench-runner",
)

_EXIT_STATUS_TO_REASON: dict[str, TerminateReason] = {
    "submitted": TerminateReason.FINISHED,
    "submit": TerminateReason.FINISHED,
    "exit_context": TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED,
    "exit_cost": TerminateReason.MAX_TURNS_EXCEEDED,
    "max_steps": TerminateReason.MAX_TURNS_EXCEEDED,
    "exit_forfeit": TerminateReason.FINISHED,
    "skip": TerminateReason.ABORTED,
    "exit_error": TerminateReason.ROLLOUT_ERROR,
    "exit_api": TerminateReason.ROLLOUT_ERROR,
    "exit_format": TerminateReason.ROLLOUT_ERROR,
}


def classify_exit_status(exit_status: str) -> TerminateReason:
    """
    Map an MLGym exit status onto a PSRL terminal reason.

    Statuses that indicate infrastructure trouble map to `ROLLOUT_ERROR` so the group
    is re-dispatched rather than teaching the policy that its actions were bad.

    Args:
        exit_status (str): Value from MLGym's `AgentInfo.exit_status`.

    Returns:
        TerminateReason: Matching terminal reason, `UNKNOWN` when unrecognized.
    """
    return _EXIT_STATUS_TO_REASON.get(exit_status, TerminateReason.UNKNOWN)


@register("mlgym_agent")
class MLGymAgentLoop(SessionAgentLoop):
    """Run one MLGym episode per request and collect its TITO trajectory."""

    def __init__(
        self,
        context: AgentLoopContext,
        runtime: Any = None,
        **kwargs: Any,
    ):
        super().__init__(context=context)
        self.runtime_config: AirsBenchRuntimeConfig = build_runtime_config(runtime)
        rollout = context.config.gen_actor_rollout_ref.rollout
        if not getattr(rollout.multi_turn, "enable", False):
            raise ValueError("The MLGym agent loop requires rollout.multi_turn.enable=True.")
        self.create_sandbox = build_sandbox_factory(rollout.agent.sandbox)
        self.overlap_sandbox_startup = rollout.agent.overlap_sandbox_startup

    async def _run_in_sandbox(self, episode: MLGymEpisode, spec: SandboxSpec) -> dict:
        """Join the first action and shell initialization before MLGym can execute any action."""
        loop = asyncio.get_running_loop()

        async def execute(first_action: asyncio.Future[None] | None = None) -> dict:
            handle = await self.create_sandbox(spec)
            try:
                async with SyncSandboxHandle(handle) as sandbox:
                    await loop.run_in_executor(_RUNNER_THREAD_POOL, episode.env.attach, sandbox)
                    if first_action is not None:
                        await first_action
                    return await loop.run_in_executor(_RUNNER_THREAD_POOL, episode.run)
            finally:
                await handle.terminate()

        if not self.overlap_sandbox_startup:
            return await execute()

        # Observe inference failures even while the sandbox service is waiting for capacity.
        query = loop.run_in_executor(_RUNNER_THREAD_POOL, episode.infer_first_action)
        runner = asyncio.create_task(execute(query))
        try:
            _, result = await asyncio.gather(query, runner)
            return result
        finally:
            query.cancel()
            runner.cancel()
            await asyncio.gather(query, runner, return_exceptions=True)

    async def _run_episode_logic(
        self,
        request: dict,
        observation: dict,
        session_id: str,
    ) -> dict:
        """
        Drive the MLGym runner inside a sandbox and return its raw result dict.

        The sandbox is created and destroyed within this method. The TITO session
        identified by `session_id` must already exist before this is called.

        Args:
            request (dict): Dataset row plus routing metadata.
            observation (dict): Output of `env.reset`, including sandbox spec fields.
            session_id (str): Active TITO session id for the current episode.

        Returns:
            dict: Raw result from `MLGymEpisode.run`, containing keys such as
                `exit_status`, `airs_scores`, `timing`, and `turns`.
        """
        spec = build_sandbox_spec(
            self.runtime_config,
            dataset_data_path=observation["dataset_data_path"],
            task_id=observation["airs_task_id"],
            episode_id=session_id,
        )
        payload = {
            "base_url": self.session_api_url(session_id),
            "model": self.model_config.path,
            "sampling_params": self.get_session_sampling_params(request),
            "task_config_path": observation["task_config_path"],
            "runtime_config": self.runtime_config,
            "max_turns": self.max_turns,
            "trajectory_id_strategy": self.trajectory_id_strategy,
        }
        started_at = time.monotonic()
        try:
            episode = await asyncio.get_running_loop().run_in_executor(_RUNNER_THREAD_POOL, MLGymEpisode, payload)
            result = await self._run_in_sandbox(episode, spec)
        except (SandboxError, asyncio.TimeoutError):
            raise
        except Exception as error:  # noqa: BLE001
            psrl_logger.exception("MLGym episode failed.")
            result = {
                "exit_status": "exit_error",
                "airs_eval_error": f"runner_error: {type(error).__name__}",
                "turns": 0,
            }
        result["timing"] = {"episode_s": time.monotonic() - started_at}
        return result

    async def run(
        self,
        request: dict,
    ) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        """
        Run one AIRS-Bench episode and report its graded outcome.

        Creates the environment, resets it to obtain the sandbox spec, creates a TITO
        session, drives the MLGym runner, fetches TITO training data, and scores the
        trajectory. On timeout the method releases the sandbox and returns
        `TRAJECTORY_TIMEOUT` without fetching TITO data.

        Args:
            request (dict): Dataset row plus routing metadata.

        Returns:
            tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
                The scored trajectory output and the terminal reason.
                Returns `(None, TerminateReason.TRAJECTORY_TIMEOUT)` on timeout,
                `(None, TerminateReason.ROLLOUT_ERROR)` when training data is absent,
                and `(None, TerminateReason.ABORTED)` when reward scoring rejects the
                trajectory.
        """
        env_class = request.get("env_class") or self.config.gen_actor_rollout_ref.rollout.agent.env.name
        env = Environment.get_environment(
            env_class,
            self.config,
            self.reward_manager,
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            runtime_config=self.runtime_config,
        )
        try:
            observation, _ = await env.reset(task=request)
            async with self.session_scope(request) as session_id:
                try:
                    result = await asyncio.wait_for(
                        self._run_episode_logic(request, observation, session_id),
                        timeout=self.runtime_config.episode_timeout_s,
                    )
                except asyncio.TimeoutError:
                    psrl_logger.warning(
                        f"AIRS-Bench timeout: task={observation['airs_task_id']!r}, "
                        f"limit={self.runtime_config.episode_timeout_s}s."
                    )
                    return None, TerminateReason.TRAJECTORY_TIMEOUT

                psrl_logger.info(
                    f"AIRS-Bench episode: task={observation['airs_task_id']!r}, "
                    f"status={result['exit_status']!r}, turns={result['turns']}, "
                    f"elapsed={result['timing'].get('episode_s', 0.0):.0f}s."
                )

                # Only the successful attempt may enqueue a reward for this request.
                reason = classify_exit_status(result["exit_status"])
                if reason.needs_worker_retry() or reason.is_aborted:
                    return None, reason

                training_data_list = await self.get_training_data(session_id)
                if not training_data_list or any(
                    item["num_turns"] == 0 or not item["response_ids"] for item in training_data_list
                ):
                    return None, TerminateReason.ROLLOUT_ERROR

                extra_fields: dict[str, Any] = {
                    "airs_task_id": observation["airs_task_id"],
                    "airs_scores": result["airs_scores"],
                    "airs_submit_count": result["airs_submit_count"],
                    "airs_validate_count": result["airs_validate_count"],
                    "airs_eval_error": result["airs_eval_error"],
                    "airs_episode_s": result["timing"].get("episode_s", 0.0),
                    "num_turns": result["turns"],
                }
                outputs = [self.build_token_output(item, extra_fields=extra_fields) for item in training_data_list]
                output: TokenOutput | list[TokenOutput] = outputs[0] if len(outputs) == 1 else outputs
                scored_output = await self.compute_reward_score(output, **request)
                if scored_output is None:
                    return None, TerminateReason.ABORTED
                return scored_output, reason
        finally:
            await env.close()
