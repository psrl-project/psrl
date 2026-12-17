"""Check service-independent handle ownership and the synchronous runner bridge."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from psrl.sandbox.config import SandboxConfig, build_sandbox_factory
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import ExecResult, SandboxSpec, SandboxStatus

pytestmark = pytest.mark.cpu_test

SPEC = SandboxSpec(image="test", episode_id="one", cpu_count=1, memory_mb=128, lifetime_s=60, persistent_shell=True)


class LocalAdapter(SandboxHandle):
    @classmethod
    @asynccontextmanager
    async def open(cls, spec):
        yield Mock(spec=SandboxHandle, sandbox_id=spec.episode_id)


@pytest.mark.parametrize("options", [{"episode_id": ""}, {"memory_mb": 0}, {"cpu_count": float("nan")}])
def test_spec_rejects_invalid_requirements_before_contacting_a_service(options):
    with pytest.raises(ValueError):
        replace(SPEC, **options)


@pytest.mark.parametrize("structured", [False, True])
async def test_config_binds_an_independent_handle_factory_without_a_worker(structured):
    path = f"{__name__}.LocalAdapter"
    config = SandboxConfig(adapter=path) if structured else OmegaConf.create({"adapter": path})
    open_sandbox = build_sandbox_factory(config)
    async with open_sandbox(SPEC) as first, open_sandbox(replace(SPEC, episode_id="two")) as second:
        assert first.sandbox_id == "one" and second.sandbox_id == "two", "Each call must open its own handle."


def test_invalid_service_configuration_fails_before_running_an_episode():
    with pytest.raises(ValueError, match="rollout.agent.sandbox"):
        build_sandbox_factory(None)
    with pytest.raises(TypeError, match="SandboxHandle"):
        build_sandbox_factory(SandboxConfig(adapter="builtins.dict"))
    with pytest.raises(TypeError, match="mapping"):
        build_sandbox_factory(OmegaConf.create({"adapter": f"{__name__}.LocalAdapter", "options": []}))
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        build_sandbox_factory(SandboxConfig(adapter=f"{__name__}.LocalAdapter", options={"invalid": True}))


async def test_sync_runner_uses_worker_loop_and_detaches_inflight_commands():
    owner = asyncio.get_running_loop()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def execute(command, **kwargs):
        assert asyncio.get_running_loop() is owner, "The session must run on the worker event loop."
        if command == "pwd":
            return ExecResult(exit_code=0, stdout="workspace")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    handle = Mock(spec=SandboxHandle, sandbox_id="episode")
    handle.exec.side_effect = execute

    def run(command):
        return sandbox.exec(command, cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=2)

    async with SyncSandboxHandle(handle) as sandbox:
        with pytest.raises(RuntimeError, match="outside"):
            run("pwd")
        result = await asyncio.to_thread(run, "pwd")
        assert result.stdout == "workspace", "Command output must reach the runner thread."
        handle.exec.assert_awaited_once_with("pwd", cwd="work", env={"A": "1"}, timeout_s=10, silence_timeout_s=2)
        await asyncio.to_thread(sandbox.write_bytes, "tools.py", b"contents")
        handle.write_bytes.assert_awaited_once_with("tools.py", b"contents")
        handle.read_bytes.return_value = b"contents"
        assert await asyncio.to_thread(sandbox.read_bytes, "tools.py") == b"contents", "File contents must round trip."
        handle.status.return_value = SandboxStatus.RUNNING
        assert await asyncio.to_thread(sandbox.status) is SandboxStatus.RUNNING, "The runner must see session status."
        pending = asyncio.create_task(asyncio.to_thread(run, "train"))
        await asyncio.wait_for(started.wait(), timeout=5)
        with pytest.raises(RuntimeError, match="already has a running command"):
            await asyncio.to_thread(run, "overlapping")
    assert cancelled.is_set(), "Teardown must interrupt in-flight commands."
    with pytest.raises(asyncio.CancelledError):
        await pending
    with pytest.raises(RuntimeError, match="ended"):
        await asyncio.to_thread(run, "late")
    with pytest.raises(RuntimeError, match="ended"):
        await asyncio.to_thread(sandbox.write_bytes, "late.py", b"")
    handle.write_bytes.assert_awaited_once()
    assert not hasattr(handle, "release"), "The runner must only receive session operations."
