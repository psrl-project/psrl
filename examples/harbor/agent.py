"""Configure Terminus 2 to send all policy calls through one PSRL session."""

import asyncio
from pathlib import Path

from harbor.agents.factory import AgentFactory
from harbor.llms.base import ContextLengthExceededError, OutputLengthExceededError
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trajectories.trajectory import Trajectory
from harbor.models.trial.config import AgentConfig
from psrl.sandbox.types import SandboxCommandTimeout
from psrl.utils.agent.thinking import harness_extra_body
from psrl.workers.agent_loop.loops.utils import TerminateReason

from examples.harbor.environment import P3BEnvironment


def create_agent(
    environment: P3BEnvironment,
    *,
    api_base: str,
    model: str,
    sampling: dict,
    thinking_template: str,
    max_turns: int,
    max_model_len: int,
):
    """Only permit the task to control the instruction and sandbox requirements."""
    call = dict(sampling)
    temperature = call.pop("temperature")
    call["extra_body"] = {
        **{key: call.pop(key) for key in ("top_k", "repetition_penalty", "ignore_eos")},
        **harness_extra_body(thinking_template),
    }
    config = AgentConfig(
        name="terminus-2",
        model_name=f"openai/{model}",
        base_url=api_base,
        model_api_format="openai_chat_completions",
        env={"OPENAI_API_KEY": "EMPTY"},
        kwargs={
            "max_turns": max_turns,
            "enable_summarize": False,
            "record_terminal_session": False,
            "temperature": temperature,
            "llm_kwargs": {"max_retries": 0, "api_key": "EMPTY"},
            "llm_call_kwargs": call,
            "model_info": {
                "max_input_tokens": max_model_len,
                "max_output_tokens": call["max_tokens"],
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
        },
    )
    return AgentFactory.create_agent_from_config(config, logs_dir=environment.trial_paths.agent_dir)


def _confirmed_completion(logs_dir: Path) -> bool:
    """Terminus 2 confirms completion with two consecutive marks, including on the last allowed turn."""
    trajectory = Trajectory.model_validate_json((logs_dir / "trajectory.json").read_bytes())
    last_steps = trajectory.steps[-2:]
    return len(last_steps) == 2 and all(
        any(call.function_name == "mark_task_complete" for call in step.tool_calls or ()) for step in last_steps
    )


async def run_agent(
    agent,
    task: Task,
    environment: P3BEnvironment,
    *,
    timeout_s: float,
    max_turns: int,
) -> TerminateReason:
    """Keep captured policy calls when a terminal interaction exhausts its budget."""
    context = AgentContext()
    deadline = asyncio.timeout(timeout_s)
    try:
        with environment.with_default_user(task.config.agent.user):
            async with deadline:
                await agent.run(instruction=task.instruction, environment=environment, context=context)
    except (ContextLengthExceededError, OutputLengthExceededError):
        return TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED
    except SandboxCommandTimeout:
        return TerminateReason.ENV_TIMEOUT
    except TimeoutError:
        if not deadline.expired():
            raise
        return TerminateReason.AGENT_TIMEOUT

    if (context.metadata or {}).get("n_episodes", 0) >= max_turns:
        if not await asyncio.to_thread(_confirmed_completion, environment.trial_paths.agent_dir):
            return TerminateReason.MAX_TURNS_EXCEEDED
    return TerminateReason.FINISHED
