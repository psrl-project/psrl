import logging
import os

from psrl.workers.agent_loop.loops.base_agent_loop import AgentLoopBase
from psrl.workers.agent_loop.loops.utils import TerminateReason, register
from psrl.workers.gen.utils import TokenOutput

psrl_logger = logging.getLogger(__name__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


@register("generate_only_agent")
class GenerateAgentLoop(AgentLoopBase):
    """Agent loop that performs single-request generation in streaming mode."""

    async def run(self, request: dict) -> tuple[TokenOutput | list[TokenOutput] | None, TerminateReason]:
        """Execute generation for a single request.

        Args:
            request (dict): Single input request.

        Returns:
            Tuple[TokenOutput, TerminateReason]:
                Generated response with metadata and termination reason.
        """
        output = await self.generate_sequence(request)
        if output is None:
            # Indicate that the request is aborted
            return None, TerminateReason.UNKNOWN

        response_budget = max(0, self.rollout_budget - len(output.prompt_ids))
        output.response_ids = output.response_ids[:response_budget]
        output.response_mask = output.response_mask[:response_budget]
        if output.response_log_probs is not None:
            output.response_log_probs = output.response_log_probs[:response_budget]
        if output.sampler_distribution is not None:
            output.sampler_distribution = (
                output.sampler_distribution.prefix(len(output.response_ids)) if output.response_ids else None
            )
        if output.routed_experts is not None:
            output.routed_experts = (
                output.routed_experts[: len(output.prompt_ids) + response_budget] if output.response_ids else None
            )
        output.num_turns = 2

        kwargs = {
            "uid": request["uid"],
            "parent_id": request.get("parent_id", None),
            "validate": request.get("validate", False),
            "data_source": request.get("data_source", "unknown"),
            "reward_model": request.get("reward_model", {}),
            "extra_info": request.get("extra_info", {}),
            "reward_model_dicts": request.get("reward_model_dicts", []),
        }

        output = await self.compute_reward_score(output, **kwargs)
        if output is None:
            # Request was aborted during reward computation (e.g. staleness check failed)
            return None, TerminateReason.ABORTED

        return output, TerminateReason.FINISHED
