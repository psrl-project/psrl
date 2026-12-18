"""Run Harbor's shared verifier on the sandbox borrowed by the reward worker."""

import asyncio
import math

from harbor.models.task.task import Task
from harbor.models.trial.config import VerifierConfig
from harbor.verifier.factory import VerifierFactory
from psrl.sandbox.handle import SandboxHandle

from examples.harbor.environment import bind_environment


async def run_verifier(task: Task, handle: SandboxHandle, reward_key: str) -> dict[str, float]:
    """Return the verifier metrics after validating the selected reward."""
    async with bind_environment(task, handle) as environment:
        with environment.with_default_user(task.config.verifier.user):
            verifier = VerifierFactory.create_verifier_from_config(
                VerifierConfig(),
                task=task,
                trial_paths=environment.trial_paths,
                environment=environment,
            )
            async with asyncio.timeout(task.config.verifier.timeout_sec):
                result = await verifier.verify()

    rewards = result.rewards
    if not rewards or reward_key not in rewards or not math.isfinite(rewards[reward_key]):
        raise ValueError(f"Harbor verifier did not produce a finite score for {reward_key!r}.")
    return dict(rewards)
