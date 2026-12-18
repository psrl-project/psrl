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
            response_log_probs=[-0.1, -0.2] + [-0.3] * index,
            num_turns=1,
            extra_fields={"episode_id": handle.sandbox_id, "trajectory_id": index},
        )
        for index in range(forks)
    ]
    return await AgentLoopBase.compute_reward_score(loop, outputs, reward_sandbox=handle, uid=17)


def _worker(manager, error=None, score=0.0):
    worker_cls = reward_worker.RewardLoopWorker.__ray_metadata__.modified_class.__ray_actor_class__
    worker = object.__new__(worker_cls)
    worker.worker_id = 0
    worker.completed = worker.failed = 0
    worker.reward_manager_client = manager
    worker._compute_score = AsyncMock(
        side_effect=RuntimeError(error) if error else None,
        return_value={"reward_score": score, "reward_extra_info": {}},
    )
    return worker


async def _result(manager, request, error=None):
    worker = _worker(manager, error)
    await worker._run_reward_loop(request)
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


@pytest.mark.parametrize("error", [None, "Verifier timeout."])
async def test_release_before_broadcasting_one_verifier_result(manager, error):
    handle = _handle("live")
    outputs = await _submit(manager, handle)
    assert len(outputs) == 2, "The manager must acknowledge the entire request."
    assert all("reward_sandbox" not in output.extra_fields for output in outputs), "Training rows must stay portable."
    request = manager.dispatch_queue.get_nowait()
    assert manager.dispatch_queue.empty(), "Sibling trajectories must enqueue one verifier."
    assert tu.get(request, "reward_sandbox")[0] is handle, "The reward input must carry the original handle."
    handle.terminate.assert_not_awaited()
    await _result(manager, request, error)
    handle.terminate.assert_awaited_once_with()
    for key in ("17_0", "17_1"):
        value = manager.request_key_to_future[key].result()
        if error:
            assert error in value["reward_error"] and "reward_score" not in value, (
                "Verification failure cannot become a zero reward."
            )
        else:
            assert value["reward_score"] == 0.0, "An explicit zero must reach every trajectory."


async def test_late_result_cannot_release_replacement(manager):
    original = _handle("first")
    replacement = _handle("retry")
    await _submit(manager, original)
    old_request = manager.dispatch_queue.get_nowait()
    await _submit(manager, replacement)
    new_request = manager.dispatch_queue.get_nowait()
    original.terminate.assert_awaited_once_with()
    await manager._dispatch_reward_requests([old_request, new_request])
    manager.reward_loop_workers[0].add_reward_requests.remote.assert_awaited_once_with([new_request])
    await _late_result(manager, old_request)
    replacement.terminate.assert_not_awaited()
    assert not manager.request_key_to_future["17_0"].done(), "A stale attempt cannot publish its reward."
    await _result(manager, new_request)
    replacement.terminate.assert_awaited_once_with()


@pytest.mark.parametrize("dispatched", [False, True])
async def test_abort_reclaims_queued_or_running_environment(manager, dispatched):
    handle = _handle("aborted")
    await _submit(manager, handle)
    request = manager.dispatch_queue.get_nowait()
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


async def test_synchronous_grading_releases_before_return(manager):
    manager.config.reward.launch_reward_fn_async = False
    handle = _handle("sync")
    worker = manager.reward_loop_workers[0]

    async def score(requests):
        await _result(manager, requests[0])

    worker.add_reward_requests.remote.side_effect = score
    outputs = await _submit(manager, handle)
    handle.terminate.assert_awaited_once_with()
    assert [row.reward_score for row in outputs] == [0.0, 0.0], "A synchronous result must reach every fork."


@pytest.mark.parametrize(("before", "after"), [(1, 2), (2, 1), (3, 2)])
async def test_retry_invalidates_all_stale_forks(manager, before, after):
    await _submit(manager, _handle("original"), forks=before)
    original = manager.dispatch_queue.get_nowait()
    previous = dict(manager.request_key_to_future)
    await _submit(manager, _handle("retry"), forks=after)
    retry = manager.dispatch_queue.get_nowait()
    await manager._dispatch_reward_requests([original, retry])
    manager.reward_loop_workers[0].add_reward_requests.remote.assert_awaited_once_with([retry])
    await _late_result(manager, original)
    for key in previous.keys() - manager.request_key_to_future.keys():
        assert previous[key].result() is None, "Superseded waiters must not receive a stale score."
    assert all(not f.done() for f in manager.request_key_to_future.values()), "Only the retry may finish."
    assert manager.ps_manager_handle.update_request_status.remote.await_count == 2, "Ignore stale status changes."
    await _result(manager, retry)
    assert not manager._sandboxes, "The retry must release the remaining handle."


async def test_failed_dispatch_releases_and_fails_reward(manager):
    handle = _handle("failed")
    await _submit(manager, handle)
    manager.reward_loop_workers[0].add_reward_requests.remote.side_effect = RuntimeError("worker unavailable")
    await manager._dispatch_reward_requests([manager.dispatch_queue.get_nowait()])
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


async def test_shutdown_interrupts_full_worker_queue(manager, monkeypatch):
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
    await _submit(manager, _handle("queued"))
    request = manager.dispatch_queue.get_nowait()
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


async def test_shared_scalar_uses_each_trajectory_length(manager, monkeypatch):
    handle = _handle("forks")
    await _submit(manager, handle)
    request = manager.dispatch_queue.get_nowait()
    worker = _worker(manager, score=0.75)
    await worker._run_reward_loop(request)
    worker._compute_score.assert_awaited_once()
    await manager._handle_reward_results([manager.result_queue.get_nowait()])
    write = AsyncMock()
    monkeypatch.setattr(reward_manager.tq, "async_kv_batch_put", write)
    await manager.wait_for_reward_ready(["17_0", "17_1"])
    fields = write.await_args.kwargs["fields"]
    assert [row.tolist() for row in fields["rm_scores"].unbind()] == [[0, 0.75], [0, 0, 0.75]], (
        "Each trajectory needs the shared reward on its own last token."
    )
    handle.terminate.assert_awaited_once_with()


async def test_inactive_sandbox_is_rejected_before_handoff(manager):
    handle = _handle("inactive")
    handle.status.return_value = SandboxStatus.TERMINATED
    with pytest.raises(SandboxSessionLost) as caught:
        await _submit(manager, handle)
    assert caught.value.sandbox_id == "inactive", "Preserve the sandbox identity."
    manager.ps_manager_handle.update_request_status.remote.assert_not_awaited()
    assert manager.dispatch_queue.empty(), "A dead sandbox cannot enter the reward queue."
    handle.terminate.assert_not_awaited()


async def test_failed_preprocessing_terminates_the_handle(manager):
    handle = _handle("invalid")
    await _submit(manager, handle)
    request = manager.dispatch_queue.get_nowait()
    worker = _worker(manager)
    worker.pre_process = Mock(side_effect=RuntimeError("Malformed request."))
    await worker._run_reward_loop(request)
    worker._compute_score.assert_not_awaited()
    handle.terminate.assert_awaited_once_with()
    result = manager.result_queue.get_nowait()
    assert "Malformed request" in result["error"], "Publish the preprocessing failure after release."
    assert not manager._sandboxes, "The reward worker has finished cleanup."


async def test_failed_termination_never_publishes_a_score(manager):
    handle = _handle("termination")
    handle.terminate.side_effect = RuntimeError("Release unavailable.")
    await _submit(manager, handle)
    await _result(manager, manager.dispatch_queue.get_nowait())
    for waiter in manager.request_key_to_future.values():
        assert "Release unavailable" in waiter.result()["reward_error"], "A failed release must be visible."
    handle.terminate.assert_awaited_once_with()


async def test_worker_termination_precedes_the_reward_callback(manager):
    handle = _handle("active")
    await _submit(manager, handle)
    request = manager.dispatch_queue.get_nowait()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def terminate():
        started.set()
        await finish.wait()

    handle.terminate.side_effect = terminate
    task = asyncio.create_task(_worker(manager)._run_reward_loop(request))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert manager.result_queue.empty(), "The callback must wait for a complete release."
    finally:
        finish.set()
        await task
    assert manager.result_queue.qsize() == 1, "Publish one result after termination."
    handle.terminate.assert_awaited_once_with()
