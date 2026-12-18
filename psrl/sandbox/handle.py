"""Define the operations available to an agent during one episode."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeAlias

from psrl.sandbox.types import ExecResult, SandboxSpec, SandboxStatus


class SandboxHandle(ABC):
    """Access one sandbox throughout an episode attempt."""

    @classmethod
    @abstractmethod
    async def create(cls, spec: SandboxSpec, **options: Any) -> SandboxHandle:
        """Allocate a dedicated sandbox or reject unsupported requirements."""

    @abstractmethod
    async def terminate(self) -> None:
        """Release the sandbox once, waiting for cleanup even on cancellation."""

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


SandboxFactory: TypeAlias = Callable[[SandboxSpec], Awaitable[SandboxHandle]]
