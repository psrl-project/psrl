import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from examples.airs_bench.config import DEFAULT_AGENT_CONFIG
from examples.airs_bench.runner import (
    build_mlgym_model_config,
    collect_scores_from_info,
)
from psrl.environments.mlgym_env import AGENT_WORKSPACE
from psrl.sandbox.types import SandboxSetupError


class FakeInfo:
    def __init__(self, score, exit_status="submitted"):
        self.score = score
        self.exit_status = exit_status


@pytest.mark.cpu_test
def test_collect_scores_separates_submit_from_validate():
    # MLGym appends one entry per submit or validate, tagged by the caller.
    info = FakeInfo(score=[{"MAE": 0.5}, {"MAE": 0.3}])

    collected = collect_scores_from_info(info, submit_count=1, validate_count=1)

    assert collected["airs_submit_count"] == 1
    assert collected["airs_validate_count"] == 1
    assert collected["airs_scores"] == [{"MAE": 0.5}, {"MAE": 0.3}]


@pytest.mark.cpu_test
def test_collect_scores_handles_no_submission():
    info = FakeInfo(score=[], exit_status="exit_context")

    collected = collect_scores_from_info(info, submit_count=0, validate_count=0)

    assert collected["airs_scores"] == []
    assert collected["airs_submit_count"] == 0


@pytest.mark.cpu_test
def test_model_config_points_litellm_at_the_session_url():
    payload = {
        "base_url": "http://router/sessions/abc/v1",
        "model": "Qwen3-4B",
        "sampling_params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 4096},
        "trajectory_id_strategy": "manual",
    }

    model_config = build_mlgym_model_config(payload)

    assert model_config["host_url"] == payload["base_url"], (
        "MLGym reaches the policy via host_url, which it forwards to litellm api_base."
    )
    assert model_config["temperature"] == 1.0
    assert model_config["top_p"] == 0.95
    completion_kwargs = model_config["completion_kwargs"]
    assert completion_kwargs["api_key"] == "EMPTY", "The session router must receive no external credentials."
    assert completion_kwargs["input_cost_per_token"] == completion_kwargs["output_cost_per_token"] == 0.0
    assert completion_kwargs["logprobs"] is True, "TITO needs per-token logprobs."
    assert completion_kwargs["top_logprobs"] == 1
    assert completion_kwargs["max_tokens"] == 4096
    assert completion_kwargs["extra_body"]["top_k"] == 20
    headers = completion_kwargs["extra_headers"]
    assert headers["x-smg-tito-trajectory-id"] == "0", "Manual trajectory id strategy requires the TITO header."


@pytest.mark.cpu_test
def test_model_config_omits_trajectory_header_for_auto_strategy():
    payload = {
        "base_url": "http://host/v1",
        "model": "m",
        "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 128},
        "trajectory_id_strategy": "auto",
    }

    model_config = build_mlgym_model_config(payload)

    headers = model_config["completion_kwargs"].get("extra_headers", {})
    assert "x-smg-tito-trajectory-id" not in headers


@pytest.mark.cpu_test
def test_model_config_drops_negative_top_k():
    payload = {
        "base_url": "http://host/v1",
        "model": "m",
        "sampling_params": {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_tokens": 128},
        "trajectory_id_strategy": "auto",
    }

    model_config = build_mlgym_model_config(payload)

    assert "extra_body" not in model_config["completion_kwargs"], (
        "A negative top_k means unset and must not be forwarded."
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("mismatch", [None, "working_dir", "open_file"])
def test_early_action_preserves_mlgym_history_and_requires_matching_state(monkeypatch, mismatch):
    pytest.importorskip("mlgym")
    from examples.airs_bench.mlgym_adapter import AirsBenchAgent
    from mlgym.agent import base

    @dataclass
    class Task:
        description: str = "Inspect the workspace."
        training_timeout: int = 60

    model = Mock()
    model.args.model_name = "policy"
    model.query.return_value = "DISCUSSION\nInspect the workspace.\nCOMMAND\n```\npwd\n```"
    monkeypatch.setattr(base, "get_model", Mock(return_value=model))
    agent = AirsBenchAgent("primary", base.AgentArguments(model=model.args, agent_config_path=DEFAULT_AGENT_CONFIG))
    env = SimpleNamespace(current_step=0, max_steps=3, task=SimpleNamespace(args=Task()), get_available_actions=list)
    observation = {"observation": None}
    agent.infer_first_action(env, observation)
    history = list(agent.history)
    agent.setup(env.task.args)
    state = {"open_file": "n/a", "working_dir": AGENT_WORKSPACE}
    if mismatch:
        state[mismatch] = "unexpected"
        with pytest.raises(SandboxSetupError, match="initial shell state"):
            agent.forward(observation, [], json.dumps(state))
    else:
        _, action, _ = agent.forward(observation, [], json.dumps(state))
        assert action.strip() == "pwd", "The first command must come from the early inference."
    assert agent.history == history and len(history) == 3, "Only one user and assistant pair may follow the system."
    model.reset_stats.assert_called_once()
    model.query.assert_called_once()
    if not mismatch:
        env.current_step += 1
        agent.forward("ok", [], json.dumps(state))
        assert model.query.call_count == 2, "The next turn must query the model with the actual observation."
