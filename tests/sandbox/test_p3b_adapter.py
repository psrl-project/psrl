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


@pytest.fixture
async def session(service, spec):
    create, allocate, sdk = service
    handle = allocate.return_value
    handle.sandbox_id = "attempt"
    adapter = await create(spec)
    yield adapter, handle, sdk
    await adapter.terminate()
    handle.terminate.assert_awaited_once_with()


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


async def test_handle_translates_commands_files_and_status(session):
    adapter, handle, sdk = session
    handle.exec.return_value = sdk.ExecResult(17, "out", "err", truncated=True)
    result = await adapter.exec("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)
    assert result == ExecResult(17, "out", "err", truncated=True), "Command failures must preserve all output."
    handle.exec.assert_awaited_once_with("run", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=3)

    await adapter.write_bytes("file", b"payload")
    handle.write_bytes.assert_awaited_once_with("file", b"payload")
    handle.read_bytes.side_effect = [b"payload", sdk.SandboxPathNotFound("Missing file.")]
    assert await adapter.read_bytes("file") == b"payload", "File transfers must preserve binary content."
    with pytest.raises(FileNotFoundError):
        await adapter.read_bytes("missing")
    handle.status.return_value = sdk.SandboxStatus.RUNNING
    assert await adapter.status() is SandboxStatus.RUNNING, "Status must use the PSRL enum."


@pytest.mark.parametrize(
    ("failure", "options", "expected"),
    [
        ("SandboxCommandTimeout", {"sandbox_preserved": True}, SandboxCommandTimeout),
        ("SandboxCommandTimeout", {"sandbox_preserved": False}, SandboxSessionLost),
        ("SandboxTransportError", {}, SandboxTransportError),
    ],
)
async def test_only_recoverable_command_timeouts_allow_continuation(session, failure, options, expected):
    adapter, handle, sdk = session
    handle.exec.side_effect = getattr(sdk, failure)("Deadline exceeded.", **options)
    with pytest.raises(expected) as caught:
        await adapter.exec("train", silence_timeout_s=1)
    recoverable = expected is SandboxCommandTimeout
    assert isinstance(caught.value, TimeoutError) == recoverable, "Only a preserved sandbox may continue."
    if expected is SandboxSessionLost:
        assert caught.value.sandbox_id == handle.sandbox_id, "A destructive timeout must identify the lost session."
    assert caught.value.__cause__ is handle.exec.side_effect, "Preserve the SDK failure."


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
async def test_lost_session_preserves_exit_details(session, label, code, reason, expected):
    adapter, handle, sdk = session
    failure = sdk.SandboxSessionLost(
        "Session lost.",
        sandbox_id="service-id",
        exit_reason=label,
        exit_code=code,
        finished_at="2026-01-01T00:00:00Z",
        state_error="Runtime report.",
    )
    handle.exec.side_effect = failure
    with pytest.raises(SandboxSessionLost) as caught:
        async with SyncSandboxHandle(adapter) as sandbox:
            await asyncio.to_thread(sandbox.exec, "train")
    error = caught.value
    assert type(error) is expected, "Only a confirmed memory failure should be classified as OOM."
    assert error.sandbox_id == failure.sandbox_id, "The error must identify the lost sandbox."
    assert error.exit_reason is reason, "The exit reason must use the common vocabulary."
    assert error.exit_code == code, "Unknown and zero exit codes must remain distinct."
    assert error.finished_at == failure.finished_at, "Keep the runtime timestamp."
    assert error.state_error == failure.state_error, "Keep the runtime evidence."
    assert error.__cause__ is failure, "The original service exception must remain available."


async def test_direct_oom_uses_the_handle_id_without_inventing_an_exit_code(session):
    adapter, handle, sdk = session
    handle.read_bytes.side_effect = sdk.SandboxOomError("Out of memory.")
    with pytest.raises(SandboxOomError) as caught:
        await adapter.read_bytes("result")
    assert caught.value.sandbox_id == handle.sandbox_id, "The SDK handle identifies the failed sandbox."
    assert caught.value.exit_reason is SandboxExitReason.OOM, "A direct memory failure must keep its cause."
    assert caught.value.exit_code is None, "Only the runtime can supply an exit code."


@pytest.mark.parametrize(
    ("failure", "options", "expected"),
    [
        ("SandboxCapacityTimeout", {"retryable": True}, SandboxBusyError),
        ("SandboxCapacityTimeout", {"retryable": False}, SandboxCapacityError),
        ("SandboxCapabilityError", {}, SandboxCapabilityError),
        ("SandboxSetupError", {}, SandboxSetupError),
        ("SandboxTransportError", {}, SandboxTransportError),
        ("SandboxError", {}, SandboxError),
    ],
)
async def test_admission_failure_has_no_session_to_release(service, spec, failure, options, expected):
    create, allocate, sdk = service
    allocate.side_effect = getattr(sdk, failure)("Rejected.", **options)
    with pytest.raises(expected) as caught:
        await create(spec)
    assert type(caught.value) is expected, "Only temporary exhaustion may produce a retryable error."
    allocate.return_value.terminate.assert_not_awaited()


async def test_termination_translates_sdk_errors(service, spec):
    create, allocate, sdk = service
    failure = sdk.SandboxTransportError("Release failed.")
    allocate.return_value.terminate.side_effect = failure
    session = await create(spec)
    with pytest.raises(SandboxTransportError) as caught:
        await session.terminate()
    assert caught.value.__cause__ is failure, "Preserve the SDK failure."
    allocate.return_value.terminate.assert_awaited_once_with()
