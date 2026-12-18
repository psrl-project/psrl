"""Grade one live Harbor environment for all trajectories of a request."""

import asyncio
from typing import Any

from tensordict import TensorDict
from verl.utils import tensordict_utils as tu

from psrl.sandbox.handle import SandboxHandle
from psrl.workers.reward.reward_loop.base import RewardLoopBase
from psrl.workers.reward.reward_loop.registry import register


@register("harbor")
class HarborRewardLoop(RewardLoopBase):
    """Grade the same sandbox that the agent used."""

    def __init__(
        self,
        config,
        tokenizer,
        compute_score,
        *,
        task_root: str,
    ):
        super().__init__(config, tokenizer, compute_score)
        if not task_root:
            raise ValueError("Harbor grading requires a configured task root.")
        self.task_root = task_root

    async def run_single(self, data: TensorDict) -> dict[str, Any]:
        from examples.harbor.task import load_task
        from examples.harbor.verifier import run_verifier

        if len(data) != 1:
            raise ValueError("Harbor grading requires exactly one request.")
        handle = tu.get(data, "reward_sandbox")[0]
        fields = tu.get(data, "tool_extra_fields")[0]
        if not isinstance(handle, SandboxHandle) or handle.sandbox_id != fields["sandbox_id"]:
            raise ValueError("The sandbox does not belong to the requested Harbor episode.")
        task = await asyncio.to_thread(load_task, self.task_root, fields["task_path"])
        key = fields["reward_key"]
        rewards = await run_verifier(task, handle, key)
        return {
            "reward_score": float(rewards[key]),
            "reward_extra_info": {"episode_id": fields["episode_id"], "reward_key": key},
            "reward_metrics": rewards,
        }
