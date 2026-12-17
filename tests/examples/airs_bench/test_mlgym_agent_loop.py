import asyncio
import threading
from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import ExecResult, SandboxCapacityError
from psrl.workers.agent_loop.loops.mlgym_agent_loop import MLGymAgentLoop, classify_exit_status
from psrl.workers.agent_loop.loops.utils import TerminateReason


@pytest.mark.cpu_test
def test_submitted_maps_to_finished():
    assert classify_exit_status("submitted") is TerminateReason.FINISHED


@pytest.mark.cpu_test
def test_context_overflow_maps_to_max_response_length():
    assert classify_exit_status("exit_context") is TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED


@pytest.mark.cpu_test
def test_max_steps_maps_to_max_turns():
    assert classify_exit_status("max_steps") is TerminateReason.MAX_TURNS_EXCEEDED


@pytest.mark.cpu_test
def test_error_statuses_map_to_rollout_error():
    for status in ("exit_error", "exit_api", "exit_format"):
        assert classify_exit_status(status) is TerminateReason.ROLLOUT_ERROR, (
            f"Unexpected classification for status={status!r}. Expected an infrastructure error."
        )


@pytest.mark.cpu_test
def test_unknown_status_maps_to_unknown():
    assert classify_exit_status("something_new") is TerminateReason.UNKNOWN


@pytest.mark.cpu_test
def test_agent_loop_is_registered_under_mlgym_agent():
    from psrl.workers.agent_loop.loops.utils import AGENT_LOOP_REGISTRY

    assert "mlgym_agent" in AGENT_LOOP_REGISTRY, "The loop must be registered for config lookup."
    assert "MLGymAgentLoop" in AGENT_LOOP_REGISTRY["mlgym_agent"]["_target_"]


@pytest.mark.cpu_test
@pytest.mark.parametrize("order", ["serial", "inference_first", "sandbox_first"])
async def test_first_action_waits_for_both_inference_and_sandbox(order):
    agent = object.__new__(MLGymAgentLoop)
    agent.overlap_sandbox_startup = order != "serial"
    worker = asyncio.get_running_loop()
    query_started = asyncio.Event()
    shell_ready = asyncio.Event()
    allow_reply = threading.Event()
    actions = []
    handle = Mock(spec=SandboxHandle, sandbox_id="one")
    handle.exec.return_value = ExecResult(0, "done")

    @asynccontextmanager
    async def open_sandbox(spec):
        actions.append("open")
        if order == "inference_first":
            await query_started.wait()
        try:
            yield handle
        finally:
            actions.append("release")

    def query():
        actions.append("query")
        worker.call_soon_threadsafe(query_started.set)
        if order == "sandbox_first":
            assert allow_reply.wait(5), "The shell must start while inference is pending."
        actions.append("reply")

    def attach(sandbox):
        actions.append("shell")
        worker.call_soon_threadsafe(shell_ready.set)

    def run():
        if order == "serial":
            query()
        actions.append("action")
        return episode.env.attach.call_args.args[0].exec("pwd").stdout

    agent.open_sandbox = open_sandbox
    episode = Mock(infer_first_action=Mock(side_effect=query), run=Mock(side_effect=run))
    episode.env.attach.side_effect = attach
    pending = asyncio.create_task(agent._run_in_sandbox(episode, Mock()))
    try:
        if order == "sandbox_first":
            await asyncio.wait_for(asyncio.gather(query_started.wait(), shell_ready.wait()), timeout=5)
            handle.exec.assert_not_awaited()
            allow_reply.set()
        assert await asyncio.wait_for(pending, timeout=5) == "done", "The agent must receive its command output."
    finally:
        allow_reply.set()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
    assert actions.count("query") == 1 and actions[-2:] == ["action", "release"], "Run and release exactly once."
    assert actions.index("action") > max(actions.index("reply"), actions.index("shell")), "Wait for both results."
    if order == "serial":
        assert actions.index("shell") < actions.index("query"), "Default inference requires the real shell."
    elif order == "inference_first":
        assert actions.index("query") < actions.index("shell"), "First inference must not require admission."
    handle.exec.assert_awaited_once()


@pytest.mark.cpu_test
@pytest.mark.parametrize("failure", ["admission", "cancellation", "query", "query_before_admission"])
async def test_overlap_failure_never_executes_a_late_action(failure):
    agent = object.__new__(MLGymAgentLoop)
    agent.overlap_sandbox_startup = True
    worker = asyncio.get_running_loop()
    query_started = asyncio.Event()
    shell_ready = asyncio.Event()
    allow_reply = threading.Event()
    query_done = asyncio.Event()
    admission_cancelled = asyncio.Event()
    released = Mock()
    handle = Mock(spec=SandboxHandle, sandbox_id="one")

    @asynccontextmanager
    async def open_sandbox(spec):
        await query_started.wait()
        if failure == "admission":
            raise SandboxCapacityError("No capacity.")
        if failure == "query_before_admission":
            allow_reply.set()
            try:
                await asyncio.Event().wait()
            finally:
                admission_cancelled.set()
        try:
            yield handle
        finally:
            released()

    def query():
        worker.call_soon_threadsafe(query_started.set)
        try:
            assert allow_reply.wait(5), "The worker must be able to cancel a pending first turn."
            if failure.startswith("query"):
                raise RuntimeError("Model failed.")
        finally:
            worker.call_soon_threadsafe(query_done.set)

    agent.open_sandbox = open_sandbox
    episode = Mock(infer_first_action=Mock(side_effect=query))
    episode.env.attach.side_effect = lambda sandbox: worker.call_soon_threadsafe(shell_ready.set)
    pending = asyncio.create_task(agent._run_in_sandbox(episode, Mock()))
    try:
        if failure in {"cancellation", "query"}:
            await asyncio.wait_for(shell_ready.wait(), timeout=5)
            if failure == "cancellation":
                pending.cancel()
            else:
                allow_reply.set()
        expected = {"admission": SandboxCapacityError, "cancellation": asyncio.CancelledError}
        with pytest.raises(expected.get(failure, RuntimeError)):
            await asyncio.wait_for(pending, timeout=5)
    finally:
        allow_reply.set()
        await asyncio.wait_for(query_done.wait(), timeout=5)
    episode.run.assert_not_called()
    handle.exec.assert_not_awaited()
    assert admission_cancelled.is_set() == (failure == "query_before_admission"), "Cancel pending admission."
    assert released.call_count == int(failure in {"query", "cancellation"}), "Only acquired sandboxes need release."
