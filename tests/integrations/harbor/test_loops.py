"""Check TITO capture, agent budgets and the original Harbor verifier contract."""

import asyncio
import io
import json
import tarfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from omegaconf import OmegaConf
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import ExecResult, SandboxBusyError, SandboxCapacityError
from psrl.workers.agent_loop.loops.harbor_agent_loop import HarborAgentLoop
from psrl.workers.agent_loop.loops.utils import TerminateReason
from psrl.workers.reward.reward_loop.harbor import HarborRewardLoop
from verl.utils import tensordict_utils as tu

pytest.importorskip("harbor")
from examples.harbor import agent as harbor_agent
from examples.harbor.environment import bind_environment
from harbor.llms.base import ContextLengthExceededError
from harbor.verifier.factory import VerifierFactory

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def loop(harbor_task_root, harbor_runtime):
    obj = HarborAgentLoop.__new__(HarborAgentLoop)
    obj.config = OmegaConf.create(
        {
            "psrl": {"deployment": {"mode": "disaggregated"}},
            "reward": {"launch_reward_fn_async": True},
            "train_actor_rollout_ref": {"rollout": {"val_kwargs": {"top_p": 0.8, "top_k": 2, "temperature": 0.0}}},
        }
    )
    obj.model_config = SimpleNamespace(path="psrl-model")
    obj.max_turns = 5
    obj.rollout_config = OmegaConf.create(
        {"response_length": 2048, "max_model_len": 4096, "top_p": 0.9, "top_k": 7, "temperature": 0.7}
    )
    obj.inference_orchestrator = None
    obj.thinking_template = "multi_traj"
    obj.task_root = str(harbor_task_root)
    obj.runtime = harbor_runtime
    obj.create_sandbox = AsyncMock(return_value=Mock(spec=SandboxHandle, sandbox_id="native"))
    obj.session_router_url = "http://router.invalid"
    obj.create_session = AsyncMock(return_value="session")
    obj.delete_session = AsyncMock()
    obj.ps_manager_handle = SimpleNamespace(
        check_aborted_requests=SimpleNamespace(remote=AsyncMock(return_value=False))
    )
    obj.reward_manager = SimpleNamespace(compute_score=AsyncMock(return_value={"accepted": True}))
    obj.get_session_data = AsyncMock(
        return_value={
            "trajectories": [
                {
                    "trajectory_id": index,
                    "accumulated_token_ids": [10, 11, 12, 13, 14],
                    "records": [
                        {"prompt_token_count": 2, "output_logprobs": [[-0.2, 12]], "finish_reason": "stop"},
                        {"prompt_token_count": 4, "output_logprobs": [[-0.4, 14]], "finish_reason": "stop"},
                    ],
                }
                for index in (0, 1)
            ]
        }
    )
    return obj


@pytest.fixture
def reward(loop):
    return HarborRewardLoop(config=loop.config, tokenizer=None, compute_score=None, task_root=loop.task_root)


def _request(**kwargs):
    return {
        "uid": 17,
        "extra_info": {"task_path": "sample"},
        "reward_model_dicts": [{"reward_loop_type": "harbor"}],
        **kwargs,
    }


@pytest.fixture
def agent_stub(loop, monkeypatch):
    fake = SimpleNamespace(setup=AsyncMock(), run=AsyncMock())
    monkeypatch.setattr(harbor_agent, "create_agent", lambda *args, **kwargs: fake)
    loop.create_sandbox.return_value.exec.return_value = ExecResult(0, "")
    return fake


@pytest.mark.parametrize("validate", [False, True])
async def test_terminus_uses_only_session_policy(loop, harbor_task, monkeypatch, validate):
    requests = []

    async def respond(client, request, **kwargs):
        requests.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-test",
                "model": "psrl-model",
                "created": 1,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", respond)
    async with bind_environment(harbor_task, SimpleNamespace(sandbox_id="one")) as env:
        agent = harbor_agent.create_agent(
            env,
            api_base=loop.session_api_url("session"),
            model=loop.model_config.path,
            sampling=loop.get_session_sampling_params(_request(validate=validate, seed=42)),
            thinking_template="multi_thinking",
            max_turns=2,
            max_model_len=4096,
        )
        await agent._llm.call(prompt="hello", message_history=[], **agent._llm_call_kwargs)
    assert len(requests) == 1, "One turn must issue one policy call."
    url, payload = requests[0]
    assert url == loop.session_api_url("session") + "/chat/completions", "Bind the endpoint to this attempt."
    assert payload["temperature"] == (0.0 if validate else 0.7), "Respect validation sampling."
    assert payload["top_k"] == (2 if validate else 7), "Forward nonstandard sampling through the request body."
    assert payload["seed"] == 42 and payload["logprobs"], "TITO needs the original sampling parameters."
    assert payload["separate_reasoning"] is False, "Keep reasoning inline for the accumulating template."


async def test_one_verifier_for_multiple_trajectories(loop, agent_stub):
    outputs, reason = await loop.run(_request())
    assert reason == TerminateReason.FINISHED and len(outputs) == 2, "Both TITO forks must be retained."
    for row in outputs:
        assert row.prompt_ids == [10, 11] and row.response_ids == [12, 13, 14], "Preserve the TITO token IDs."
        assert row.response_mask == [1, 0, 1], "The observation between policy turns must be masked."
        assert row.response_log_probs[::2] == pytest.approx([-0.2, -0.4]), "Keep the captured log probabilities."
    agent_stub.setup.assert_awaited_once()
    agent_stub.run.assert_awaited_once()
    loop.delete_session.assert_awaited_once_with("session")
    loop.reward_manager.compute_score.assert_awaited_once()
    data = loop.reward_manager.compute_score.await_args.args[0]
    assert tu.get(data, "n_trajectory")[0] == 2, "The manager must see both forks in one request."
    handle = tu.get(data, "reward_sandbox")[0]
    assert handle is loop.create_sandbox.return_value, "Hand the original sandbox directly to the verifier."
    assert handle.sandbox_id == outputs[0].extra_fields["sandbox_id"], "Check the sandbox identity."
    spec = loop.create_sandbox.await_args.args[0]
    assert spec.episode_id == outputs[0].extra_fields["episode_id"], "Use the same attempt for agent and grading."
    loop.create_sandbox.return_value.terminate.assert_not_awaited()


@pytest.mark.parametrize("bad_logprobs", [None, [], [[float("nan"), 12]]])
async def test_incomplete_capture_never_submits_a_reward(loop, agent_stub, bad_logprobs):
    first = loop.get_session_data.return_value["trajectories"][0]["records"][0]
    first["output_logprobs"] = bad_logprobs
    with pytest.raises(ValueError, match="policy log probabilities"):
        await loop.run(_request())
    loop.reward_manager.compute_score.assert_not_awaited()
    loop.create_sandbox.return_value.terminate.assert_awaited_once()


@pytest.mark.parametrize("failure", ["rejected", "no_capture", "setup", "cancelled", "submit"])
async def test_failed_handoff_releases_sandbox(loop, agent_stub, failure):
    if failure == "rejected":
        loop.reward_manager.compute_score.return_value = {"accepted": False}
        assert await loop.run(_request()) == (None, TerminateReason.ABORTED), "Honor rejected handoffs."
    elif failure == "no_capture":
        loop.get_session_data.return_value = {"trajectories": []}
        assert await loop.run(_request()) == (None, TerminateReason.ROLLOUT_ERROR), "Empty sessions require retry."
        loop.reward_manager.compute_score.assert_not_awaited()
    else:
        target = {"setup": agent_stub.setup, "cancelled": agent_stub.run, "submit": loop.reward_manager.compute_score}[
            failure
        ]
        error = asyncio.CancelledError if failure == "cancelled" else RuntimeError
        target.side_effect = error
        with pytest.raises(error):
            await loop.run(_request())
    loop.create_sandbox.return_value.terminate.assert_awaited_once()
    loop.delete_session.assert_awaited_once_with("session")


async def test_ps_abort_interrupts_terminal_wait(loop, agent_stub):
    pending = asyncio.Event()

    async def wait_for_command(**kwargs):
        await pending.wait()

    agent_stub.run.side_effect = wait_for_command
    loop.ps_manager_handle.check_aborted_requests.remote.return_value = True
    assert await asyncio.wait_for(loop.run(_request()), 4) == (None, TerminateReason.ABORTED), "Stop on PS abort."
    loop.create_sandbox.return_value.terminate.assert_awaited_once()
    loop.reward_manager.compute_score.assert_not_awaited()


async def test_agent_timeout_grades_existing_capture(loop, agent_stub, monkeypatch):
    async def hang(**kwargs):
        await asyncio.Event().wait()

    agent_stub.run.side_effect = hang
    monkeypatch.setattr("examples.harbor.task.agent_timeout", lambda *args: 0.01)
    outputs, reason = await loop.run(_request())
    assert reason == TerminateReason.AGENT_TIMEOUT and len(outputs) == 2, (
        "A timeout can still yield valid training data."
    )
    loop.reward_manager.compute_score.assert_awaited_once()


@pytest.mark.parametrize(
    ("marks", "expected"),
    [
        ((True, True), TerminateReason.FINISHED),
        ((False, True), TerminateReason.MAX_TURNS_EXCEEDED),
        ((True, False), TerminateReason.MAX_TURNS_EXCEEDED),
    ],
)
async def test_last_turn_confirmation(loop, agent_stub, marks, expected):
    async def finish(*, environment, instruction, context):
        context.metadata = {"n_episodes": 2}
        steps = []
        for index, marked in enumerate(marks, start=1):
            call = {"tool_call_id": str(index), "function_name": "mark_task_complete", "arguments": {}}
            steps.append(
                {"step_id": index, "message": "done", "source": "agent", "tool_calls": [call] if marked else []}
            )
        trajectory = {"agent": {"name": "terminus-2", "version": "test"}, "steps": steps}
        (environment.trial_paths.agent_dir / "trajectory.json").write_text(json.dumps(trajectory))

    loop.max_turns = 2
    agent_stub.run.side_effect = finish
    outputs, reason = await loop.run(_request())
    assert reason == expected and len(outputs) == 2, "Only a confirmed completion may end the last turn normally."
    loop.reward_manager.compute_score.assert_awaited_once()


async def test_context_budget_and_inference_timeout_are_distinct(loop, agent_stub):
    agent_stub.run.side_effect = ContextLengthExceededError("limit")
    _, reason = await loop.run(_request())
    assert reason == TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED, "Capture before context exhaustion is usable."
    agent_stub.run.side_effect = TimeoutError("gateway")
    with pytest.raises(TimeoutError, match="gateway"):
        await loop.run(_request())
    loop.reward_manager.compute_score.assert_awaited_once()
    loop.create_sandbox.return_value.terminate.assert_awaited_once()


def _archive(files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for name, raw in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    return data.getvalue()


@pytest.mark.parametrize("score", [0.0, 1.0])
async def test_native_verifier_reads_original_sandbox(loop, reward, agent_stub, score):
    await loop.run(_request())
    data = loop.reward_manager.compute_score.await_args.args[0]
    commands = []

    async def execute(command, **kwargs):
        commands.append((command, kwargs.get("env")))
        return ExecResult(0, "")

    handle = loop.create_sandbox.return_value
    handle.exec.side_effect = execute
    handle.read_bytes.return_value = _archive({"reward.json": json.dumps({"reward": score, "aux": 0.25}).encode()})
    result = await reward.run_single(data)
    assert result["reward_score"] == score, "Keep the exact reward, including zero."
    assert "acc" not in result["reward_extra_info"], "Continuous metrics are not binary accuracy."
    assert result["reward_metrics"]["aux"] == 0.25, "Preserve additional verifier metrics."
    assert any(env == {"TEST": "verifier"} for _, env in commands), "Apply verifier variables only during grading."
    loop.create_sandbox.return_value.terminate.assert_not_awaited()


@pytest.mark.parametrize("score", [0.0, 1.0, 0.5])
async def test_binary_verification_reports_validation_accuracy(loop, agent_stub, score):
    await loop.run(_request(validate=True))
    data = loop.reward_manager.compute_score.await_args.args[0]
    handle = loop.create_sandbox.return_value
    handle.read_bytes.return_value = _archive({"reward.txt": str(score).encode()})
    reward = HarborRewardLoop(loop.config, None, None, task_root=loop.task_root, binary_reward=True)
    if score == 0.5:
        with pytest.raises(ValueError, match="binary"):
            await reward.run_single(data)
        return
    result = await reward.run_single(data)
    assert result["reward_extra_info"]["acc"] == result["reward_score"] == score, "Log the verifier result."


@pytest.mark.parametrize("rewards", [{}, {"wrong": 1}, {"reward": float("nan")}])
async def test_ungraded_episode_raises(loop, reward, agent_stub, monkeypatch, rewards):
    await loop.run(_request())
    data = loop.reward_manager.compute_score.await_args.args[0]
    verifier = SimpleNamespace(verify=AsyncMock(return_value=SimpleNamespace(rewards=rewards)))
    monkeypatch.setattr(VerifierFactory, "create_verifier_from_config", lambda *args, **kwargs: verifier)
    with pytest.raises(ValueError, match="finite"):
        await reward.run_single(data)


async def test_verifier_timeout_propagates(loop, reward, agent_stub, harbor_task, monkeypatch):
    await loop.run(_request())
    data = loop.reward_manager.compute_score.await_args.args[0]
    harbor_task.config.verifier.timeout_sec = 0.01
    monkeypatch.setattr("examples.harbor.task.load_task", lambda *args: harbor_task)
    verifier = SimpleNamespace(verify=asyncio.Event().wait)
    monkeypatch.setattr(VerifierFactory, "create_verifier_from_config", lambda *args, **kwargs: verifier)
    with pytest.raises(TimeoutError):
        await reward.run_single(data)


async def test_busy_admission_retries_the_same_episode(loop, agent_stub):
    create = loop.create_sandbox
    create.side_effect = [SandboxBusyError("Busy."), create.return_value]
    outputs, _ = await loop.run(_request())
    first, second = create.await_args_list
    assert first == second, "A retry must preserve the original sandbox specification."
    assert outputs[0].extra_fields["episode_id"] == first.args[0].episode_id, "Keep the same attempt."
    create.return_value.terminate.assert_not_awaited()


async def test_build_timeout_bounds_capacity_wait(loop, agent_stub, harbor_task, monkeypatch):
    harbor_task.config.environment.build_timeout_sec = 0.05
    monkeypatch.setattr("examples.harbor.task.load_task", lambda *args: harbor_task)
    loop.create_sandbox.side_effect = SandboxBusyError("Busy.")
    with pytest.raises(TimeoutError):
        await loop.run(_request())
    loop.create_sandbox.assert_awaited_once()
    loop.reward_manager.compute_score.assert_not_awaited()


async def test_permanent_admission_failure_is_immediate(loop, agent_stub):
    loop.create_sandbox.side_effect = SandboxCapacityError("Rejected.")
    with pytest.raises(SandboxCapacityError, match="Rejected"):
        await loop.run(_request())
    loop.create_sandbox.assert_awaited_once()
    loop.reward_manager.compute_score.assert_not_awaited()


async def test_verifier_rejects_unrelated_handle(loop, reward, agent_stub):
    await loop.run(_request())
    data = loop.reward_manager.compute_score.await_args.args[0]
    loop.create_sandbox.return_value.sandbox_id = "wrong"
    with pytest.raises(ValueError, match="does not belong"):
        await reward.run_single(data)
