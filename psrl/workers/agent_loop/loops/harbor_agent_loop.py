"""Run a Harbor agent and transfer its live sandbox to the reward manager."""

import asyncio
import math
from typing import Any
from uuid import uuid4

from omegaconf import DictConfig
from tenacity import AsyncRetrying, retry_if_exception_type, wait_exponential_jitter

from psrl.sandbox.config import build_sandbox_factory
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import SandboxBusyError
from psrl.utils.agent.thinking import select_trajectories
from psrl.utils.dataset.utils import normalize_reward_model_dicts
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.loops.session_agent_loop import SessionAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason, register
from psrl.workers.gen.utils import TokenOutput


@register("harbor_agent")
class HarborAgentLoop(SessionAgentLoop):
    """Run one single-instruction task with a fresh environment for each attempt."""

    def __init__(
        self,
        context: AgentLoopContext,
        runtime: DictConfig,
        **kwargs: Any,
    ):
        super().__init__(context)
        self.runtime = runtime
        self.task_root = self.config.harbor.task_root
        self.thinking_template = self.config.psrl.agentic_rl.thinking_template
        self.create_sandbox = build_sandbox_factory(self.rollout_config.agent.sandbox)
        if not self.task_root:
            raise ValueError("Harbor requires a configured task root.")
        if not self.max_turns or self.max_turns < 1 or self.runtime.max_tokens_per_turn < 1:
            raise ValueError("Harbor requires a positive turn limit and per-turn token budget.")

    @staticmethod
    def _validate_records(records: list[dict]) -> None:
        """Require captured policy probabilities before TITO fills missing values with zeros."""
        SessionAgentLoop._validate_records(records)
        for index, record in enumerate(records):
            logprobs = record.get("output_logprobs")
            if not logprobs or any(not math.isfinite(pair[0]) for pair in logprobs):
                raise ValueError(f"Missing or non-finite Harbor policy log probabilities at turn {index}.")

    async def run(self, request: dict) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        specs = normalize_reward_model_dicts(request.get("reward_model_dicts"))
        if sum(spec.get("reward_loop_type") == "harbor" for spec in specs) != 1:
            raise ValueError("A Harbor request must select exactly one Harbor verifier.")
        if request.get("validate", False):
            return await self._run_attempt(request)

        # The agent may be waiting on a shell command when the policy server aborts a request.
        attempt = asyncio.create_task(self._run_attempt(request))
        try:
            while not attempt.done():
                done, _ = await asyncio.wait([attempt], timeout=1)
                if not done and await self.ps_manager_handle.check_aborted_requests.remote(request["uid"]):
                    return None, TerminateReason.ABORTED
            return attempt.result()
        finally:
            if not attempt.done():
                attempt.cancel()
                await asyncio.gather(attempt, return_exceptions=True)

    async def _run_attempt(self, request: dict) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        from examples.harbor.task import load_task, sandbox_spec

        info = request["extra_info"]
        task = await asyncio.to_thread(load_task, self.task_root, info["task_path"])
        fields = {
            "episode_id": uuid4().hex,
            "task_path": info["task_path"],
            "reward_key": info.get("reward_key", "reward"),
        }
        spec = sandbox_spec(task, fields["episode_id"], self.runtime)
        # Temporary capacity pressure must not consume a fresh rollout attempt.
        retry = AsyncRetrying(
            retry=retry_if_exception_type(SandboxBusyError),
            wait=wait_exponential_jitter(initial=0.25, max=5),
        )
        async with asyncio.timeout(task.config.environment.build_timeout_sec):
            handle = await retry(self.create_sandbox, spec)
        accepted = False
        try:
            fields["sandbox_id"] = handle.sandbox_id
            training_data, reason = await self._collect(request, task, handle)
            trajectories = select_trajectories(self.thinking_template, training_data)
            if not trajectories or any(not item["num_turns"] or not item["response_ids"] for item in trajectories):
                return None, TerminateReason.ROLLOUT_ERROR
            outputs = [self.build_token_output(item, extra_fields=fields) for item in trajectories]
            if any(not any(output.response_mask) or output.response_log_probs is None for output in outputs):
                raise ValueError("Harbor needs TITO tokens with a training mask and policy log probabilities.")
            scored = await self.compute_reward_score(outputs, reward_sandbox=handle, **request)
            if scored is None:
                return None, TerminateReason.ABORTED
            accepted = True
            return scored, reason
        finally:
            if not accepted:
                await handle.terminate()

    async def _collect(self, request: dict, task, handle: SandboxHandle) -> tuple[list[dict], TerminateReason]:
        from examples.harbor.agent import create_agent, run_agent
        from examples.harbor.environment import bind_environment
        from examples.harbor.task import agent_timeout

        sampling = self.get_session_sampling_params(request)
        sampling["max_tokens"] = min(sampling["max_tokens"], self.runtime.max_tokens_per_turn)
        async with bind_environment(task, handle) as environment:
            async with asyncio.timeout(task.config.environment.build_timeout_sec):
                await environment.start()
            async with self.session_scope(request) as session_id:
                agent = create_agent(
                    environment,
                    api_base=self.session_api_url(session_id),
                    model=self.model_config.path,
                    sampling=sampling,
                    thinking_template=self.thinking_template,
                    max_turns=self.max_turns,
                    max_model_len=self.rollout_config.max_model_len or self.prompt_length + self.response_length,
                )
                async with asyncio.timeout(task.config.environment.build_timeout_sec):
                    await agent.setup(environment=environment)
                async with self.generation_lease(bool(request.get("validate", False))):
                    reason = await run_agent(
                        agent,
                        task,
                        environment,
                        timeout_s=agent_timeout(task, self.runtime),
                        max_turns=self.max_turns,
                    )
                return await self.get_training_data(session_id), reason
