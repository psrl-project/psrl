"""
Verify committed rollout identities remain indexable during advantage computation.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from psrl.trainer.ppo import ray_trainer
from psrl.utils.sampler_distribution import SamplerCapture, SamplerDistribution
from psrl.workers.agent_loop import worker as worker_module
from psrl.workers.agent_loop.agent_data.base import SessionData, Trajectory
from psrl.workers.agent_loop.agent_data.conversation_agent_data import ConversationAgentData
from psrl.workers.gen.utils import TokenOutput
from transfer_queue import KVBatchMeta
from verl.utils import tensordict_utils as tu

pytestmark = pytest.mark.cpu_test


@pytest.mark.asyncio
async def test_multi_turn_capture_preserves_tool_gap_and_trims_overflow():
    agent = object.__new__(ConversationAgentData)
    agent.session_data = SessionData(trajectories=[Trajectory(prompt_ids=[1, 2])])
    agent.config = OmegaConf.create(
        {
            "gen_actor_rollout_ref": {
                "rollout": {"prompt_length": 2, "response_length": 3, "agent": {"traj_reward_mode": "step"}}
            },
            "reward": {"launch_reward_fn_async": False},
        }
    )
    for ids in ([3], [4, 5]):
        dist = SamplerDistribution.from_topk_rows(
            np.array([[token, 0] for token in ids]), np.array([[0.0, -np.inf]] * len(ids))
        )
        agent.append_assistant_tokens(
            TokenOutput(
                prompt_ids=[1, 2],
                response_ids=ids,
                response_mask=[1] * len(ids),
                response_log_probs=[0.0] * len(ids),
                sampler_distribution=dist,
            )
        )
        if ids == [3]:
            agent.append_user_tokens([99])

    output = await agent.finalize_output()
    fields = output.as_dict(sampler_capture=SamplerCapture(mode="support", budget=1))
    assert output.response_ids == [3, 99, 4], "Apply the response budget to the whole trajectory."
    assert fields["rollout_topk_lengths"].tolist() == [0, 1, 0, 1, 0], "Leave the tool prediction empty."
    assert fields["rollout_support_ids"].tolist() == [3, 4], "Drop the support of the trimmed token."


@pytest.fixture
def worker(monkeypatch):
    cls = worker_module.PSRL_AgentLoopWorker.__ray_metadata__.modified_class
    worker = object.__new__(cls)
    worker.overlong_filtering = False
    worker.sampler_capture = SamplerCapture()
    worker._compute_multi_modal_inputs = lambda output, input_ids: {}
    worker._compute_position_ids = lambda input_ids, attention_mask, multimodal: torch.arange(
        input_ids.shape[-1]
    ).unsqueeze(0)
    worker.agent_loop_manager = SimpleNamespace(
        put_result=SimpleNamespace(remote=AsyncMock()), fail_pipeline=SimpleNamespace(remote=AsyncMock())
    )
    worker.ps_manager_handle = SimpleNamespace(
        update_request_status=SimpleNamespace(remote=AsyncMock(return_value=True)),
        abort_requests=SimpleNamespace(remote=AsyncMock()),
    )
    monkeypatch.setattr(worker_module.tq, "async_kv_batch_put", AsyncMock())
    return worker


@pytest.mark.asyncio
async def test_support_overflow_fails_before_completion(worker):
    worker.sampler_capture = SamplerCapture(mode="support", budget=1)
    dist = SamplerDistribution.from_topk_rows(np.array([[2, 3]]), np.array([[-0.7, -0.7]]))
    output = TokenOutput(prompt_ids=[1], response_ids=[2], response_mask=[1], sampler_distribution=dist)
    batch = tu.get_tensordict({"uid": [7], "validate": [False], "version_tag": [0]})
    with pytest.raises(ValueError, match="budget"):
        await worker.postprocess_output(output, batch)
    worker.ps_manager_handle.update_request_status.remote.assert_not_awaited()
    worker.ps_manager_handle.abort_requests.remote.assert_awaited_once_with([7], is_validate=False)
    worker.agent_loop_manager.fail_pipeline.remote.assert_awaited_once()
    worker_module.tq.async_kv_batch_put.assert_not_awaited()
    worker.agent_loop_manager.put_result.remote.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_id", [None, 3])
@pytest.mark.parametrize("trajectory_count", [1, 2])
async def test_committed_output_reaches_advantage_with_prompt_identity(
    worker, monkeypatch, parent_id, trajectory_count
):
    request = {"uid": [7], "validate": [False], "version_tag": [0]}
    if parent_id is not None:
        request["parent_id"] = [parent_id]
    outputs = [
        TokenOutput(prompt_ids=[1, 2], response_ids=[3] * (i + 1), response_mask=[1] * (i + 1))
        for i in range(trajectory_count)
    ]

    await worker.postprocess_output(outputs, tu.get_tensordict(request))

    committed = worker_module.tq.async_kv_batch_put.call_args.kwargs
    payload = committed["fields"]
    expected_parent = 7 if parent_id is None else parent_id
    assert tu.get(payload, "parent_id") == [expected_parent] * trajectory_count, (
        "Every committed trajectory must retain its prompt identity."
    )
    masks = [torch.ones(i + 1, dtype=torch.int64) for i in range(trajectory_count)]
    payload["response_mask"] = torch.nested.as_nested_tensor(masks, layout=torch.jagged)
    payload["rm_scores"] = torch.nested.as_nested_tensor([mask.float() for mask in masks], layout=torch.jagged)
    monkeypatch.setattr(ray_trainer.tq, "kv_batch_get", lambda **kwargs: payload)
    put = Mock()
    monkeypatch.setattr(ray_trainer.tq, "kv_batch_put", put)
    trainer = object.__new__(ray_trainer.PSRL_RayPPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"adv_estimator": "grpo", "gamma": 1.0, "lam": 1.0, "use_kl_in_reward": False},
            "gen_actor_rollout_ref": {"rollout": {"n": 1 if parent_id is None else 2}},
        }
    )
    batch = KVBatchMeta(
        keys=committed["keys"],
        tags=[{"uid": 7, "parent_id": expected_parent}] * trajectory_count,
        partition_id="train",
    )

    trainer._compute_advantage(batch, {})

    written = put.call_args.kwargs["fields"]
    for field in ("advantages", "returns"):
        assert [row.numel() for row in written[field].unbind()] == list(range(1, trajectory_count + 1)), (
            "Advantage output must preserve each trajectory's response length."
        )
        assert torch.isfinite(written[field].values()).all(), "Advantage output must remain finite."
