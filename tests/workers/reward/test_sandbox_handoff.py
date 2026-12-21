"""Exercise the reward manager's responsibility for live verifier sandboxes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import SandboxSessionLost, SandboxStatus
from psrl.utils.server.command import Command, CommandType
from psrl.workers.agent_loop.loops.base_agent_loop import AgentLoopBase
from psrl.workers.gen.utils import TokenOutput
from psrl.workers.reward import reward_manager, reward_worker
from psrl.workers.reward.reward_manager import RewardLoopManager
from verl.utils import tensordict_utils as tu

pytestmark = pytest.mark.cpu_test


def _remote(**kwargs):
    return SimpleNamespace(remote=AsyncMock(**kwargs))


@pytest.fixture
def manager(tmp_path):
    config = OmegaConf.create(
        {
            "psrl": {"logging_path": str(tmp_path), "rollout_coordination": {"redundant_rollout": {"enable": False}}},
            "reward": {
                "launch_reward_fn_async": True,
                "reward_normalization": None,
                "reward_loop_worker": {"result_queue_size": 8, "result_drain_batch_size": 8},
            },
            "gen_actor_rollout_ref": {"rollout": {"n": 1}},
            "train_actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
        }
    )
    ps = SimpleNamespace(update_request_status=_remote(return_value=[True]))
    worker = SimpleNamespace(add_reward_requests=_remote(), abort_requests=_remote())
    return RewardLoopManager(config, ps, [worker], is_validate=False)


def _handle(episode: str) -> SandboxHandle:
    handle = Mock(spec=SandboxHandle, sandbox_id=episode)
    handle.status.return_value = SandboxStatus.RUNNING
    return handle


async def _submit(manager, handle, forks=2):
    loop = SimpleNamespace(config=manager.config, reward_manager=manager)
    outputs = [
        TokenOutput(
            prompt_ids=[1],
            response_ids=[2, 3] + [4] * index,
            response_mask=[1] * (2 + index),
            num_turns=1,
            extra_fields={"episode_id": handle.sandbox_id, "trajectory_id": index},
        )
        for index in range(forks)
    ]
    return await AgentLoopBase.compute_reward_score(loop, outputs, reward_sandbox=handle, uid=17)


@pytest.fixture
async def queued(manager):
    handle = _handle("queued")
    await _submit(manager, handle)
    return handle, manager.dispatch_queue.get_nowait()


@pytest.fixture
def verifier(manager):
    worker_cls = reward_worker.RewardLoopWorker.__ray_metadata__.modified_class.__ray_actor_class__
    worker = object.__new__(worker_cls)
    worker.worker_id = 0
    worker.completed = worker.failed = 0
    worker.reward_manager_client = manager
    worker._compute_score = AsyncMock(return_value={"reward_score": 0.0, "reward_extra_info": {}})
    return worker


async def _grade(manager, verifier, request):
    await verifier._run_reward_loop(request)
    await manager._handle_reward_results([manager.result_queue.get_nowait()])


async def _late_result(manager, request):
    await manager.put_reward_result(
        {
            "uid": 17,
            "attempt_id": tu.get(request, "attempt_id")[0],
            "is_validate": False,
            "request_keys": tu.get(request, "request_keys")[0],
            "worker_id": 0,
            "result": {"reward_score": 0.0, "reward_extra_info": {}},
            "response_len": 2,
        }
    )
    await manager._handle_reward_results([manager.result_queue.get_nowait()])


@pytest.mark.parametrize("score", [0.0, 0.75])
async def test_one_verification_scores_each_trajectory_at_its_last_token(manager, verifier, monkeypatch, score):
    handle = _handle("live")
    outputs = await _submit(manager, handle)
    assert len(outputs) == 2, "The manager must acknowledge the entire request."
    assert all("reward_sandbox" not in output.extra_fields for output in outputs), "Training rows must stay portable."
    request = manager.dispatch_queue.get_nowait()
    assert manager.dispatch_queue.empty(), "Sibling trajectories must enqueue one verifier."
    assert tu.get(request, "reward_sandbox")[0] is handle, "The reward input must carry the original handle."
    handle.terminate.assert_not_awaited()

    verifier._compute_score.return_value["reward_score"] = score
    await _grade(manager, verifier, request)
    verifier._compute_score.assert_awaited_once()
    handle.terminate.assert_awaited_once_with()
    keys = ["17_0", "17_1"]
    for key in keys:
        assert manager.request_key_to_future[key].result()["reward_score"] == score, "Keep explicit zero rewards."

    write = AsyncMock()
    monkeypatch.setattr(reward_manager.tq, "async_kv_batch_put", write)
    await manager.wait_for_reward_ready(keys)
    scores = write.await_args.kwargs["fields"]["rm_scores"]
    assert [row.tolist() for row in scores.unbind()] == [[0, score], [0, 0, score]], "Use each response length."


@pytest.mark.parametrize("stage", ["preprocess", "score", "terminate"])
async def test_verification_failure_releases_without_publishing_a_score(manager, verifier, queued, stage):
    handle, request = queued
    error = RuntimeError(f"Failed during {stage}.")
    if stage == "preprocess":
        verifier.pre_process = Mock(side_effect=error)
    elif stage == "score":
        verifier._compute_score.side_effect = error
    else:
        handle.terminate.side_effect = error

    await _grade(manager, verifier, request)
    if stage == "preprocess":
        verifier._compute_score.assert_not_awaited()
    else:
        verifier._compute_score.assert_awaited_once()
    handle.terminate.assert_awaited_once_with()
    assert not manager._sandboxes, "The manager must retire the failed attempt."
    for key in ("17_0", "17_1"):
        result = manager.request_key_to_future[key].result()
        assert str(error) in result["reward_error"] and "reward_score" not in result, "Never score a failed attempt."


@pytest.mark.parametrize("dispatched", [False, True])
async def test_abort_reclaims_queued_or_running_environment(manager, queued, dispatched):
    handle, request = queued
    if dispatched:
        await manager._dispatch_reward_requests([request])
    manager.ps_manager_handle.update_request_status.remote.return_value = [False]
    handler = asyncio.create_task(manager._command_event_handler())
    try:
        count = await asyncio.wait_for(manager.exec_command(Command(CommandType.ABORT, uids=[17])), timeout=3)
        assert count == 2, "Abort must wake both trajectory waiters."
        handle.terminate.assert_awaited_once_with()
        worker = manager.reward_loop_workers[0]
        if dispatched:
            worker.abort_requests.remote.assert_awaited_once_with(["17_0", "17_1"])
        else:
            await manager._dispatch_reward_requests([request])
            worker.add_reward_requests.remote.assert_not_awaited()
    finally:
        manager.stop_command_loop_task = True
        await handler


async def test_shutdown_reclaims_accepted_request_before_dispatch(manager):
    handle = _handle("queued")
    await _submit(manager, handle)
    await manager.stop_busy_loop()
    await manager.stop_busy_loop()
    handle.terminate.assert_awaited_once_with()


async def test_rejected_handoff_leaves_cleanup_with_submitter(manager):
    manager.ps_manager_handle.update_request_status.remote.return_value = [False]
    handle = _handle("rejected")
    assert await _submit(manager, handle) is None, "The submitter must receive a negative acknowledgement."
    await manager.stop_busy_loop()
    assert manager.dispatch_queue.empty(), "A rejected request cannot run a verifier."
    handle.terminate.assert_not_awaited()


async def test_synchronous_grading_releases_before_return(manager, verifier):
    manager.config.reward.launch_reward_fn_async = False
    handle = _handle("sync")
    worker = manager.reward_loop_workers[0]

    async def score(requests):
        await _grade(manager, verifier, requests[0])

    worker.add_reward_requests.remote.side_effect = score
    outputs = await _submit(manager, handle)
    handle.terminate.assert_awaited_once_with()
    assert [row.reward_score for row in outputs] == [0.0, 0.0], "A synchronous result must reach every fork."


@pytest.mark.parametrize(("before", "after"), [(2, 2), (1, 2), (2, 1), (3, 2)])
async def test_retry_isolates_handles_and_ignores_stale_results(manager, verifier, before, after):
    original, replacement = _handle("original"), _handle("retry")
    await _submit(manager, original, forks=before)
    old_request = manager.dispatch_queue.get_nowait()
    previous = dict(manager.request_key_to_future)
    await _submit(manager, replacement, forks=after)
    retry = manager.dispatch_queue.get_nowait()
    original.terminate.assert_awaited_once_with()
    await manager._dispatch_reward_requests([old_request, retry])
    manager.reward_loop_workers[0].add_reward_requests.remote.assert_awaited_once_with([retry])

    await _late_result(manager, old_request)
    replacement.terminate.assert_not_awaited()
    assert manager._sandboxes[17][1] is replacement, "A late callback must leave the new handle registered."
    current = set(tu.get(retry, "request_keys")[0])
    assert manager.request_key_to_future.keys() == current, "Only the new trajectories should have waiters."
    for key in previous.keys() - current:
        assert previous[key].result() is None, "Superseded waiters must not receive a stale score."
    assert all(not f.done() for f in manager.request_key_to_future.values()), "Only the retry may finish."
    assert manager.ps_manager_handle.update_request_status.remote.await_count == 2, "Ignore stale status changes."

    await _grade(manager, verifier, retry)
    replacement.terminate.assert_awaited_once_with()
    assert not manager._sandboxes, "The retry must release the remaining handle."


async def test_failed_dispatch_releases_and_fails_reward(manager, queued):
    handle, request = queued
    manager.reward_loop_workers[0].add_reward_requests.remote.side_effect = RuntimeError("worker unavailable")
    await manager._dispatch_reward_requests([request])
    handle.terminate.assert_awaited_once_with()
    await manager._handle_reward_results([manager.result_queue.get_nowait()])
    with pytest.raises(RuntimeError, match="worker unavailable"):
        await manager.wait_for_reward_ready(["17_0", "17_1"])


async def test_shutdown_while_awaiting_admission_rejects_handoff(manager):
    async def stop(*args, **kwargs):
        await manager.stop_busy_loop()
        return [True]

    manager.ps_manager_handle.update_request_status.remote.side_effect = stop
    handle = _handle("late")
    assert await _submit(manager, handle) is None, "The submitter must keep ownership after shutdown."
    assert not manager._sandboxes and manager.dispatch_queue.empty(), "Shutdown must not strand a handle."
    handle.terminate.assert_not_awaited()


async def test_shutdown_interrupts_full_worker_queue(manager, queued, monkeypatch):
    worker_cls = reward_worker.RewardLoopWorker.__ray_metadata__.modified_class.__ray_actor_class__
    monkeypatch.setattr(reward_worker.tq, "init", Mock())
    monkeypatch.setattr(worker_cls, "_init_reward_fn", Mock())
    manager.config.reward.reward_loop_worker.max_concurrency_per_worker = 1
    manager.config.reward.reward_loop_worker.queue_size_per_worker = 1
    worker = worker_cls(manager.config, None, None, [], is_validate=False)
    running = asyncio.Event()

    async def block(request):
        running.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(worker, "_run_reward_loop", block)
    _, request = queued
    worker.start_busy_loop()
    try:
        admission = asyncio.create_task(worker.add_reward_requests([request] * 3))
        await asyncio.wait_for(running.wait(), timeout=2)
        await asyncio.wait_for(worker.stop_busy_loop(), timeout=2)
        await asyncio.wait_for(admission, timeout=2)
        assert not worker.pending_reward_queue and not worker.reward_tasks, "Stop must cancel queued and active work."
        assert not worker._semaphore.locked(), "A cancelled verifier must return its slot."
    finally:
        await manager.stop_busy_loop()


async def test_inactive_sandbox_is_rejected_before_handoff(manager):
    handle = _handle("inactive")
    handle.status.return_value = SandboxStatus.TERMINATED
    with pytest.raises(SandboxSessionLost) as caught:
        await _submit(manager, handle)
    assert caught.value.sandbox_id == "inactive", "Preserve the sandbox identity."
    manager.ps_manager_handle.update_request_status.remote.assert_not_awaited()
    assert manager.dispatch_queue.empty(), "A dead sandbox cannot enter the reward queue."
    handle.terminate.assert_not_awaited()


async def test_worker_termination_precedes_the_reward_callback(manager, verifier, queued):
    handle, request = queued
    started = asyncio.Event()
    finish = asyncio.Event()

    async def terminate():
        started.set()
        await finish.wait()

    handle.terminate.side_effect = terminate
    task = asyncio.create_task(verifier._run_reward_loop(request))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert manager.result_queue.empty(), "The callback must wait for a complete release."
    finally:
        finish.set()
        await task
    assert manager.result_queue.qsize() == 1, "Publish one result after termination."
    handle.terminate.assert_awaited_once_with()
