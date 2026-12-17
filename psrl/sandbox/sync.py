"""Run synchronous agent commands on the event loop that owns the sandbox handle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import TypeVar

from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import ExecResult, SandboxStatus

_T = TypeVar("_T")


class SyncSandboxHandle:
    """
    Expose one episode's sandbox to a synchronous runner thread.

    The episode releases the handle. A timed out runner can outlive its episode,
    so the runner cannot submit commands once detached.
    """

    def __init__(self, sandbox: SandboxHandle) -> None:
        self._loop = asyncio.get_running_loop()
        self._sandbox: SandboxHandle | None = sandbox
        self.sandbox_id = sandbox.sandbox_id
        self._pending: asyncio.Task | None = None

    async def __aenter__(self) -> SyncSandboxHandle:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Interrupt pending commands before the episode releases its handle."""
        self._sandbox = None
        if self._pending is not None:
            self._pending.cancel()
            await asyncio.gather(self._pending, return_exceptions=True)

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        silence_timeout_s: float | None = None,
    ) -> ExecResult:
        """Execute a command on the handle's event loop."""
        return self._submit(
            lambda sandbox: sandbox.exec(
                command, cwd=cwd, env=env, timeout_s=timeout_s, silence_timeout_s=silence_timeout_s
            )
        )

    def read_bytes(self, path: str) -> bytes:
        """Read a file on the handle's event loop."""
        return self._submit(lambda sandbox: sandbox.read_bytes(path))

    def write_bytes(self, path: str, data: bytes) -> None:
        """Install a runner file through the same handle as the commands."""
        self._submit(lambda sandbox: sandbox.write_bytes(path, data))

    def status(self) -> SandboxStatus:
        """Query the state of the episode's sandbox."""
        return self._submit(lambda sandbox: sandbox.status())

    def _submit(self, operation: Callable[[SandboxHandle], Awaitable[_T]]) -> _T:
        if self._loop.is_closed():
            raise RuntimeError("The sandbox episode has ended.")
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            raise RuntimeError("Synchronous sandbox commands must run outside the worker event loop.")
        return asyncio.run_coroutine_threadsafe(self._run(operation), self._loop).result()

    async def _run(self, operation: Callable[[SandboxHandle], Awaitable[_T]]) -> _T:
        if self._sandbox is None:
            raise RuntimeError("The sandbox episode has ended.")
        if self._pending is not None:
            raise RuntimeError("The persistent shell already has a running command.")
        self._pending = asyncio.current_task()
        try:
            return await operation(self._sandbox)
        finally:
            self._pending = None
