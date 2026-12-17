"""Define the operations available to an agent during one episode."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from typing import Any, TypeAlias

from psrl.sandbox.types import ExecResult, SandboxSpec, SandboxStatus


class SandboxHandle(ABC):
    """Access one sandbox throughout an episode attempt."""

    @classmethod
    @abstractmethod
    def open(cls, spec: SandboxSpec, **options: Any) -> AbstractAsyncContextManager[SandboxHandle]:
        """
        Open a dedicated sandbox for one execution attempt.

        Reject unsupported requirements before yielding a new handle.
        Wait for release on context exit even under repeated cancellation.
        """

    @property
    @abstractmethod
    def sandbox_id(self) -> str:
        """Identify this sandbox for diagnostics."""

    @abstractmethod
    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        silence_timeout_s: float | None = None,
    ) -> ExecResult:
        """
        Execute a command and return its output even for nonzero exit codes.

        Raises:
            SandboxCommandTimeout: The command stopped and the session is usable.
            SandboxSessionLost: The episode must abandon this session.
        """

    @abstractmethod
    async def read_bytes(self, path: str) -> bytes:
        """Read a file from the sandbox."""

    @abstractmethod
    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write a file in the sandbox."""

    @abstractmethod
    async def status(self) -> SandboxStatus:
        """Query the state of the sandbox."""


SandboxFactory: TypeAlias = Callable[[SandboxSpec], AbstractAsyncContextManager[SandboxHandle]]
