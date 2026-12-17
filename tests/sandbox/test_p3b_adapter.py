"""Verify the adapter against SDK types with an isolated transport."""

import asyncio
import sys
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf
from psrl.sandbox import backends
from psrl.sandbox.config import DEFAULT_SANDBOX_CONFIG, build_sandbox_factory
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import (
    ExecResult,
    Mount,
    SandboxCapabilityError,
    SandboxCapacityError,
    SandboxCommandTimeout,
    SandboxError,
    SandboxExitReason,
    SandboxOomError,
    SandboxSessionLost,
    SandboxSetupError,
    SandboxSpec,
    SandboxStatus,
    SandboxTransportError,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def spec():
    return SandboxSpec(
        image="task:v1",
        episode_id="one",
        cpu_count=1.5,
        memory_mb=1024,
        lifetime_s=600,
        persistent_shell=True,
        mounts=(Mount("data", "workspace/data", read_only=True),),
        env={"VAR": "value"},
        metadata={"task": "t", "owner_id": "ignored"},
    )


@pytest.fixture
def service(monkeypatch):
    sdk = pytest.importorskip("p3b")
    transport = AsyncMock()
    transport.contract.return_value = {"owner_heartbeat_interval_s": 30, "owner_silence_ttl_s": 90}
    constructor = Mock(return_value=transport)
    monkeypatch.setattr(sdk.session, "SandboxClient", constructor)
    monkeypatch.setenv("PSRL_P3B_ENDPOINT", "service:9000")
    config = OmegaConf.load(DEFAULT_SANDBOX_CONFIG)
    config.options.resource_class = "training"
    open_sandbox = build_sandbox_factory(config)
    constructor.assert_not_called()
    return open_sandbox, transport, sdk


def test_missing_sdk_is_only_required_for_selected_adapter(monkeypatch):
    # Hydra can resolve a cached module from its parent package before importing it.
    monkeypatch.delattr(backends, "p3b", raising=False)
    monkeypatch.delitem(sys.modules, "psrl.sandbox.backends.p3b", raising=False)
    monkeypatch.setitem(sys.modules, "p3b", None)
    with pytest.raises(ImportError, match="p3b SDK"):
        build_sandbox_factory(OmegaConf.load(DEFAULT_SANDBOX_CONFIG))


async def test_concurrent_episodes_share_one_owner_and_release_independently(service, spec):
    open_sandbox, transport, sdk = service
    first = AsyncMock(sandbox_id="first")
    second = AsyncMock(sandbox_id="second")
    transport.create.side_effect = [first, second]
    ready = asyncio.Event()
    finish = asyncio.Event()

    async def episode():
        async with open_sandbox(spec) as session:
            assert isinstance(session, SandboxHandle), "Agents must receive PSRL sandbox handles."
            assert session.sandbox_id == "first", "The adapter must retain the service ID."
            assert not hasattr(session, "release"), "The agent must not own the release operation."
            ready.set()
            await finish.wait()

    pending = asyncio.create_task(episode())
    try:
        await asyncio.wait_for(ready.wait(), timeout=5)
        another_loop = build_sandbox_factory(OmegaConf.load(DEFAULT_SANDBOX_CONFIG))
        async with another_loop(replace(spec, episode_id="two", persistent_shell=False)) as session:
            assert session.sandbox_id == "second", "Concurrent episodes must have independent sessions."
        second.release.assert_awaited_once_with()
        first.release.assert_not_awaited()
        transport.contract.assert_awaited_once_with()
        sdk.session.SandboxClient.assert_called_once_with("service:9000")
        transport.close.assert_not_awaited()
        one, two = [entry.args[0] for entry in transport.create.await_args_list]
        owner = one.metadata["owner_id"]
        assert owner and owner != "ignored", "The SDK must choose the owner."
        assert one == sdk.SandboxSpec(
            source=sdk.Source.image("task:v1"),
            resources=sdk.Resources(cpu_count=1.5, memory_mb=1024),
            mounts=(sdk.Mount("data", "workspace/data", read_only=True),),
            env={"VAR": "value"},
            resource_class="training",
            workflow_id="one",
            idempotency_key="one",
            metadata={"task": "t", "owner_id": owner},
            lifetime_s=600,
            exec_mode=sdk.ExecMode.PERSISTENT,
        ), "The adapter must translate all requirements and preserve the SDK owner."
        assert two == replace(
            one, workflow_id="two", idempotency_key="two", exec_mode=sdk.ExecMode.ONE_SHOT, resource_class="rollout"
        ), "Each attempt must keep its identity, resource class and requested shell mode."
        assert spec.metadata["owner_id"] == "ignored", "Translation must leave the input specification unchanged."
    finally:
        finish.set()
        await pending
    first.release.assert_awaited_once_with()
    transport.close.assert_awaited_once_with()


async def test_one_factory_keeps_a_separate_handle_for_each_multiturn_episode(service, spec):
    open_sandbox, transport, sdk = service
    first, second = AsyncMock(sandbox_id="first"), AsyncMock(sandbox_id="second")
    first.exec.return_value = sdk.ExecResult(0, "first")
    second.exec.return_value = sdk.ExecResult(0, "second")
    transport.create.side_effect = [first, second]

    async with open_sandbox(spec) as outer:
        assert (await outer.exec("init")).stdout == "first", "Setup must use the first handle."
        async with open_sandbox(replace(spec, episode_id="two")) as inner:
            assert outer is not inner, "Overlapping episodes require independent handles."
            results = await asyncio.gather(outer.exec("step"), inner.exec("step"))
            assert [result.stdout for result in results] == ["first", "second"], "Commands must stay isolated."
        second.release.assert_awaited_once_with()
        first.release.assert_not_awaited()
        assert (await outer.exec("grade")).stdout == "first", "Grading must use the original handle."
    assert transport.create.await_count == 2, "Each episode must create exactly one sandbox."
    first.release.assert_awaited_once_with()
    second.release.assert_awaited_once_with()
    transport.close.assert_awaited_once_with()


async def test_handle_translates_commands_files_and_status(service, spec):
    open_sandbox, transport, sdk = service
    handle = transport.create.return_value
    handle.exec.return_value = sdk.ExecResult(17, "out", "err", truncated=True)
    handle.read_bytes.return_value = b"payload"
    handle.status.return_value = sdk.SandboxStatus.RUNNING
    async with open_sandbox(spec) as session:
        result = await session.exec("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)
        assert result == ExecResult(17, "out", "err", truncated=True), "Command failures must preserve all output."
        handle.exec.assert_awaited_once_with("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)
        await session.write_bytes("file", b"payload")
        handle.write_bytes.assert_awaited_once_with("file", b"payload")
        assert await session.read_bytes("file") == b"payload", "File transfers must preserve binary content."
        assert await session.status() is SandboxStatus.RUNNING, "Status must use the PSRL enum."
    handle.release.assert_awaited_once_with()


@pytest.mark.parametrize("preserved", [True, False])
async def test_only_recoverable_command_timeouts_reach_the_agent_as_timeouts(service, spec, preserved):
    open_sandbox, transport, sdk = service
    failure = sdk.SandboxCommandTimeout("Deadline exceeded.", sandbox_preserved=preserved)
    transport.create.return_value.sandbox_id = "attempt"
    transport.create.return_value.exec.side_effect = failure
    with pytest.raises(SandboxCommandTimeout if preserved else SandboxSessionLost) as error:
        async with open_sandbox(spec) as session:
            await session.exec("train")
    assert isinstance(error.value, TimeoutError) == preserved, "A lost session must stop the episode."
    if not preserved:
        assert error.value.sandbox_id == "attempt", "A destructive timeout must identify the lost session."
    assert error.value.__cause__ is failure, "The SDK error must remain available for diagnostics."
    transport.create.return_value.release.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("label", "code", "reason", "expected"),
    [
        ("oom", 137, SandboxExitReason.OOM, SandboxOomError),
        ("exited", 137, SandboxExitReason.CONTAINER_EXITED, SandboxSessionLost),
        ("exited", 0, SandboxExitReason.CONTAINER_EXITED, SandboxSessionLost),
        ("reaped_lifetime", None, SandboxExitReason.REAPED_LIFETIME, SandboxSessionLost),
        ("reclaimed_orphan", None, SandboxExitReason.RECLAIMED_ORPHAN, SandboxSessionLost),
        ("unrecognized", None, SandboxExitReason.UNKNOWN, SandboxSessionLost),
        ("", None, SandboxExitReason.UNKNOWN, SandboxSessionLost),
    ],
)
async def test_lost_session_preserves_exit_details_and_releases_once(service, spec, label, code, reason, expected):
    open_sandbox, transport, sdk = service
    handle = transport.create.return_value
    handle.sandbox_id = "attempt"
    failure = sdk.SandboxSessionLost(
        "Session lost.",
        sandbox_id="attempt",
        exit_reason=label,
        exit_code=code,
        finished_at="2026-01-01T00:00:00Z",
        state_error="Runtime report.",
    )
    handle.exec.side_effect = failure
    with pytest.raises(SandboxSessionLost) as caught:
        async with open_sandbox(spec) as session, SyncSandboxHandle(session) as sandbox:
            await asyncio.to_thread(sandbox.exec, "train")
    error = caught.value
    assert type(error) is expected, "Only a confirmed memory failure should be classified as OOM."
    assert error.sandbox_id == failure.sandbox_id, "The error must identify the lost sandbox."
    assert error.exit_reason is reason, "The exit reason must use the common vocabulary."
    assert error.exit_code == code, "Unknown and zero exit codes must remain distinct."
    assert error.finished_at == failure.finished_at, "Keep the runtime timestamp."
    assert error.state_error == failure.state_error, "Keep the runtime evidence."
    assert error.__cause__ is failure, "The original service exception must remain available."
    handle.release.assert_awaited_once_with()
    transport.close.assert_awaited_once_with()


async def test_direct_oom_uses_the_handle_id_without_inventing_an_exit_code(service, spec):
    open_sandbox, transport, sdk = service
    handle = transport.create.return_value
    handle.sandbox_id = "attempt"
    handle.read_bytes.side_effect = sdk.SandboxOomError("Out of memory.")
    with pytest.raises(SandboxOomError) as caught:
        async with open_sandbox(spec) as session:
            await session.read_bytes("result")
    assert caught.value.sandbox_id == "attempt", "The SDK handle identifies the failed sandbox."
    assert caught.value.exit_reason is SandboxExitReason.OOM, "A direct memory failure must keep its cause."
    assert caught.value.exit_code is None, "Only the runtime can supply an exit code."
    handle.release.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        ("SandboxCapacityTimeout", SandboxCapacityError),
        ("SandboxCapabilityError", SandboxCapabilityError),
        ("SandboxSetupError", SandboxSetupError),
        ("SandboxTransportError", SandboxTransportError),
        ("SandboxError", SandboxError),
    ],
)
async def test_admission_failure_has_no_session_to_release(service, spec, failure, expected):
    open_sandbox, transport, sdk = service
    transport.create.side_effect = getattr(sdk, failure)("Rejected.")
    with pytest.raises(expected) as error:
        async with open_sandbox(spec):
            pytest.fail("Failed admission must not yield a session.")
    assert type(error.value) is expected, "Admission must report a service-independent error."
    transport.create.return_value.release.assert_not_awaited()
    transport.close.assert_awaited_once_with()


async def test_transport_timeout_never_claims_the_session_is_usable(service, spec):
    open_sandbox, transport, sdk = service
    transport.create.return_value.exec.side_effect = sdk.SandboxTransportError("Silence timeout exceeded.")
    with pytest.raises(SandboxTransportError) as error:
        async with open_sandbox(spec) as session:
            await session.exec("train", silence_timeout_s=1)
    assert not isinstance(error.value, TimeoutError), "Unknown command state must abort the attempt."
    transport.create.return_value.release.assert_awaited_once_with()


async def test_failed_episode_and_retry_use_separate_handles(service, spec):
    open_sandbox, transport, sdk = service
    first, retry = AsyncMock(sandbox_id="first"), AsyncMock(sandbox_id="retry")
    first.read_bytes.side_effect = sdk.SandboxPathNotFound("Missing file.")
    transport.create.side_effect = [first, retry]
    with pytest.raises(ValueError, match="runner"):
        async with open_sandbox(spec) as session:
            with pytest.raises(FileNotFoundError):
                await session.read_bytes("missing")
            raise ValueError("The runner failed.")
    first.release.assert_awaited_once_with()
    async with open_sandbox(replace(spec, episode_id="retry")) as session:
        assert session.sandbox_id == "retry", "Retrying an episode must request a fresh sandbox."
    retry.release.assert_awaited_once_with()


@pytest.mark.parametrize("release_fails", [False, True])
async def test_cancellation_during_release_waits_for_the_sdk(service, spec, release_fails):
    open_sandbox, transport, sdk = service
    started = asyncio.Event()
    finish = asyncio.Event()

    async def release():
        started.set()
        await finish.wait()
        if release_fails:
            raise sdk.SandboxTransportError("Release failed.")

    transport.create.return_value.release.side_effect = release

    async def episode():
        async with open_sandbox(spec):
            pass

    pending = asyncio.create_task(episode())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        for _ in range(3):
            pending.cancel()
            await asyncio.sleep(0)
            assert not pending.done(), "The release must complete before cancellation propagates."
        finish.set()
        with pytest.raises(SandboxTransportError if release_fails else asyncio.CancelledError):
            await pending
        transport.create.return_value.release.assert_awaited_once_with()
        transport.close.assert_awaited_once_with()
    finally:
        finish.set()
        await asyncio.gather(pending, return_exceptions=True)
