"""Translate sandbox requests, operations and errors between PSRL and P3B."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import (
    ExecResult,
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

try:
    import p3b
except ModuleNotFoundError as exc:
    if exc.name != "p3b":
        raise
    raise ModuleNotFoundError("The P3B adapter requires the p3b SDK. See psrl/sandbox/README.md.") from exc


@contextmanager
def _translate_errors(sandbox_id: str = "") -> Iterator[None]:
    """Keep service failures distinct from command results and episode timeouts."""
    try:
        yield
    except p3b.SandboxCommandTimeout as exc:
        if exc.sandbox_preserved:
            raise SandboxCommandTimeout(str(exc)) from exc
        raise SandboxSessionLost(str(exc), sandbox_id=sandbox_id) from exc
    except p3b.SandboxCapabilityError as exc:
        raise SandboxCapabilityError(str(exc)) from exc
    except p3b.SandboxCapacityTimeout as exc:
        if exc.retryable:
            raise SandboxBusyError(str(exc)) from exc
        raise SandboxCapacityError(str(exc)) from exc
    except p3b.SandboxTransportError as exc:
        raise SandboxTransportError(str(exc)) from exc
    except p3b.SandboxSetupError as exc:
        raise SandboxSetupError(str(exc)) from exc
    except p3b.SandboxOomError as exc:
        raise SandboxOomError(str(exc), sandbox_id=sandbox_id, exit_reason=SandboxExitReason.OOM) from exc
    except p3b.SandboxSessionLost as exc:
        try:
            reason = SandboxExitReason(exc.exit_reason)
        except ValueError:
            reason = SandboxExitReason.UNKNOWN
        error = SandboxOomError if reason is SandboxExitReason.OOM else SandboxSessionLost
        raise error(
            str(exc),
            sandbox_id=exc.sandbox_id or sandbox_id,
            exit_reason=reason,
            exit_code=exc.exit_code,
            finished_at=exc.finished_at,
            state_error=exc.state_error,
        ) from exc
    except p3b.SandboxPathNotFound as exc:
        raise FileNotFoundError(str(exc)) from exc
    except p3b.SandboxError as exc:
        raise SandboxError(str(exc)) from exc


class P3bAdapter(SandboxHandle):
    """Translate operations for a single P3B handle."""

    def __init__(self, handle: p3b.SandboxHandle) -> None:
        self._handle = handle

    @classmethod
    async def create(
        cls,
        spec: SandboxSpec,
        *,
        endpoint: str,
        resource_class: str,
    ) -> P3bAdapter:
        request = p3b.SandboxSpec(
            source=p3b.Source.image(spec.image),
            resources=p3b.Resources(cpu_count=spec.cpu_count, memory_mb=spec.memory_mb, disk_mb=spec.disk_mb),
            mounts=tuple(p3b.Mount(m.source, m.target, read_only=m.read_only) for m in spec.mounts),
            env=spec.env,
            workdir=spec.workdir,
            exec_mode=p3b.ExecMode.PERSISTENT if spec.persistent_shell else p3b.ExecMode.ONE_SHOT,
            lifetime_s=spec.lifetime_s,
            workflow_id=spec.episode_id,
            idempotency_key=spec.episode_id,
            resource_class=resource_class,
            metadata=spec.metadata,
        )
        with _translate_errors():
            return cls(await p3b.SandboxHandle.create(request, endpoint=endpoint))

    async def terminate(self) -> None:
        with _translate_errors(self.sandbox_id):
            await self._handle.terminate()

    @property
    def sandbox_id(self) -> str:
        return self._handle.sandbox_id

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        silence_timeout_s: float | None = None,
    ) -> ExecResult:
        with _translate_errors(self.sandbox_id):
            result = await self._handle.exec(
                command, cwd=cwd, env=env, timeout_s=timeout_s, silence_timeout_s=silence_timeout_s
            )
        return ExecResult(result.exit_code, result.stdout, result.stderr, result.truncated)

    async def read_bytes(self, path: str) -> bytes:
        with _translate_errors(self.sandbox_id):
            return await self._handle.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        with _translate_errors(self.sandbox_id):
            await self._handle.write_bytes(path, data)

    async def status(self) -> SandboxStatus:
        with _translate_errors(self.sandbox_id):
            status = await self._handle.status()
        return SandboxStatus(status.value)
