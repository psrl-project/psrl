"""Verify the adapter against SDK types with an isolated transport."""

import asyncio
import sys
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from psrl.sandbox import backends
from psrl.sandbox.config import DEFAULT_SANDBOX_CONFIG, build_sandbox_factory
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import (
    ExecResult,
    Mount,
    SandboxBusyError,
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
        disk_mb=512,
        workdir="workspace",
        lifetime_s=600,
        persistent_shell=True,
        mounts=(Mount("data", "workspace/data", read_only=True),),
        env={"VAR": "value"},
        metadata={"task": "t", "owner_id": "ignored"},
    )


@pytest.fixture
def service(monkeypatch):
    sdk = pytest.importorskip("p3b")
    allocate = AsyncMock(spec=sdk.SandboxHandle.create)
    monkeypatch.setattr(sdk.SandboxHandle, "create", allocate)
    monkeypatch.setenv("PSRL_P3B_ENDPOINT", "service:9000")
    config = OmegaConf.load(DEFAULT_SANDBOX_CONFIG)
    config.options.resource_class = "training"
    create = build_sandbox_factory(config)
    allocate.assert_not_awaited()
    return create, allocate, sdk


def test_missing_sdk_is_only_required_for_selected_adapter(monkeypatch):
    # Hydra can resolve a cached module from its parent package before importing it.
    monkeypatch.delattr(backends, "p3b", raising=False)
    monkeypatch.delitem(sys.modules, "psrl.sandbox.backends.p3b", raising=False)
    monkeypatch.setitem(sys.modules, "p3b", None)
    with pytest.raises(ImportError, match="p3b SDK"):
        build_sandbox_factory(OmegaConf.load(DEFAULT_SANDBOX_CONFIG))


async def test_concurrent_episodes_preserve_requests_and_terminate_independently(service, spec):
    create, allocate, sdk = service
    first, second = AsyncMock(sandbox_id="first"), AsyncMock(sandbox_id="second")
    first.exec.return_value = sdk.ExecResult(0, "first")
    second.exec.return_value = sdk.ExecResult(0, "second")
    allocate.side_effect = [first, second]

    outer = await create(spec)
    assert isinstance(outer, SandboxHandle), "Agents must receive PSRL sandbox handles."
    assert outer.sandbox_id == "first", "The adapter must retain the service ID."
    assert (await outer.exec("init")).stdout == "first", "Setup must use the first handle."
    another = build_sandbox_factory(OmegaConf.load(DEFAULT_SANDBOX_CONFIG))
    inner = await another(replace(spec, episode_id="two", persistent_shell=False))
    assert inner.sandbox_id == "second", "Concurrent episodes must have independent sessions."
    results = await asyncio.gather(outer.exec("step"), inner.exec("step"))
    assert [result.stdout for result in results] == ["first", "second"], "Commands must stay isolated."
    await inner.terminate()
    second.terminate.assert_awaited_once_with()
    first.terminate.assert_not_awaited()
    assert (await outer.exec("grade")).stdout == "first", "Grading must use the original handle."
    await outer.terminate()
    first.terminate.assert_awaited_once_with()

    one, two = allocate.await_args_list
    assert one.kwargs == two.kwargs == {"endpoint": "service:9000"}, "Bind the configured SDK endpoint."
    request = sdk.SandboxSpec(
        source=sdk.Source.image("task:v1"),
        resources=sdk.Resources(cpu_count=1.5, memory_mb=1024, disk_mb=512),
        workdir="workspace",
        mounts=(sdk.Mount("data", "workspace/data", read_only=True),),
        env={"VAR": "value"},
        resource_class="training",
        workflow_id="one",
        idempotency_key="one",
        metadata=spec.metadata,
        lifetime_s=600,
        exec_mode=sdk.ExecMode.PERSISTENT,
    )
    assert one.args == (request,), "The adapter must translate the task requirements."
    assert two.args == (
        replace(
            request,
            workflow_id="two",
            idempotency_key="two",
            exec_mode=sdk.ExecMode.ONE_SHOT,
            resource_class="rollout",
        ),
    ), "Each attempt must keep its own identity, resource class and shell mode."
    assert spec.metadata["owner_id"] == "ignored", "Translation must leave the input specification unchanged."


async def test_handle_translates_commands_files_and_status(service, spec):
    create, allocate, sdk = service
    handle = allocate.return_value
    handle.exec.return_value = sdk.ExecResult(17, "out", "err", truncated=True)
    handle.read_bytes.return_value = b"payload"
    handle.status.return_value = sdk.SandboxStatus.RUNNING
    session = await create(spec)
    result = await session.exec("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)
    assert result == ExecResult(17, "out", "err", truncated=True), "Command failures must preserve all output."
    handle.exec.assert_awaited_once_with("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)
    await session.write_bytes("file", b"payload")
    handle.write_bytes.assert_awaited_once_with("file", b"payload")
    assert await session.read_bytes("file") == b"payload", "File transfers must preserve binary content."
    assert await session.status() is SandboxStatus.RUNNING, "Status must use the PSRL enum."
    await session.terminate()
    handle.terminate.assert_awaited_once_with()


@pytest.mark.parametrize("preserved", [True, False])
async def test_only_recoverable_command_timeouts_reach_the_agent_as_timeouts(service, spec, preserved):
    create, allocate, sdk = service
    failure = sdk.SandboxCommandTimeout("Deadline exceeded.", sandbox_preserved=preserved)
    allocate.return_value.sandbox_id = "attempt"
    allocate.return_value.exec.side_effect = failure
    with pytest.raises(SandboxCommandTimeout if preserved else SandboxSessionLost) as error:
        session = await create(spec)
        await session.exec("train")
    assert isinstance(error.value, TimeoutError) == preserved, "A lost session must stop the episode."
    if not preserved:
        assert error.value.sandbox_id == "attempt", "A destructive timeout must identify the lost session."
    assert error.value.__cause__ is failure, "The SDK error must remain available for diagnostics."
    await session.terminate()
    allocate.return_value.terminate.assert_awaited_once_with()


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
    create, allocate, sdk = service
    handle = allocate.return_value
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
        session = await create(spec)
        async with SyncSandboxHandle(session) as sandbox:
            await asyncio.to_thread(sandbox.exec, "train")
    error = caught.value
    assert type(error) is expected, "Only a confirmed memory failure should be classified as OOM."
    assert error.sandbox_id == failure.sandbox_id, "The error must identify the lost sandbox."
    assert error.exit_reason is reason, "The exit reason must use the common vocabulary."
    assert error.exit_code == code, "Unknown and zero exit codes must remain distinct."
    assert error.finished_at == failure.finished_at, "Keep the runtime timestamp."
    assert error.state_error == failure.state_error, "Keep the runtime evidence."
    assert error.__cause__ is failure, "The original service exception must remain available."
    await session.terminate()
    handle.terminate.assert_awaited_once_with()


async def test_direct_oom_uses_the_handle_id_without_inventing_an_exit_code(service, spec):
    create, allocate, sdk = service
    handle = allocate.return_value
    handle.sandbox_id = "attempt"
    handle.read_bytes.side_effect = sdk.SandboxOomError("Out of memory.")
    with pytest.raises(SandboxOomError) as caught:
        session = await create(spec)
        await session.read_bytes("result")
    assert caught.value.sandbox_id == "attempt", "The SDK handle identifies the failed sandbox."
    assert caught.value.exit_reason is SandboxExitReason.OOM, "A direct memory failure must keep its cause."
    assert caught.value.exit_code is None, "Only the runtime can supply an exit code."
    await session.terminate()
    handle.terminate.assert_awaited_once_with()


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
    create, allocate, sdk = service
    allocate.side_effect = getattr(sdk, failure)("Rejected.")
    with pytest.raises(expected) as error:
        await create(spec)
    assert type(error.value) is expected, "Admission must report a service-independent error."
    allocate.return_value.terminate.assert_not_awaited()


@pytest.mark.parametrize(("retryable", "expected"), [(True, SandboxBusyError), (False, SandboxCapacityError)])
async def test_only_temporary_exhaustion_allows_an_admission_retry(service, spec, retryable, expected):
    create, allocate, sdk = service
    allocate.side_effect = sdk.SandboxCapacityTimeout("Rejected.", retryable=retryable)
    with pytest.raises(expected) as caught:
        await create(spec)
    assert type(caught.value) is expected, "A permanent refusal must never enter the capacity wait loop."
    allocate.return_value.terminate.assert_not_awaited()


async def test_transport_timeout_never_claims_the_session_is_usable(service, spec):
    create, allocate, sdk = service
    allocate.return_value.exec.side_effect = sdk.SandboxTransportError("Silence timeout exceeded.")
    with pytest.raises(SandboxTransportError) as error:
        session = await create(spec)
        await session.exec("train", silence_timeout_s=1)
    assert not isinstance(error.value, TimeoutError), "Unknown command state must abort the attempt."
    await session.terminate()
    allocate.return_value.terminate.assert_awaited_once_with()


async def test_failed_episode_and_retry_use_separate_handles(service, spec):
    create, allocate, sdk = service
    first, retry = AsyncMock(sandbox_id="first"), AsyncMock(sandbox_id="retry")
    first.read_bytes.side_effect = sdk.SandboxPathNotFound("Missing file.")
    allocate.side_effect = [first, retry]
    session = await create(spec)
    try:
        with pytest.raises(FileNotFoundError):
            await session.read_bytes("missing")
    finally:
        await session.terminate()
    first.terminate.assert_awaited_once_with()
    session = await create(replace(spec, episode_id="retry"))
    assert session.sandbox_id == "retry", "Retrying an episode must request a fresh sandbox."
    await session.terminate()
    retry.terminate.assert_awaited_once_with()


async def test_termination_translates_sdk_errors(service, spec):
    create, allocate, sdk = service
    failure = sdk.SandboxTransportError("Release failed.")
    allocate.return_value.terminate.side_effect = failure
    session = await create(spec)
    with pytest.raises(SandboxTransportError) as caught:
        await session.terminate()
    assert caught.value.__cause__ is failure, "Preserve the SDK failure."
    allocate.return_value.terminate.assert_awaited_once_with()
