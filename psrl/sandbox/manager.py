"""Thin sandbox lease manager delegating execution and placement to backends (p3b)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from psrl.sandbox.async_utils import complete_cleanup
from psrl.sandbox.core import (
    SandboxBackend,
    SandboxCapabilityError,
    SandboxSession,
    SandboxSpec,
    SandboxStatePolicy,
    SnapshotKind,
    SnapshotRef,
)


@dataclass
class SandboxLease:
    """Managed handle pairing a live `SandboxSession` with its owning `SandboxManager`."""

    manager: SandboxManager
    session: SandboxSession
    backend_name: str
    _released: bool = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self.manager.release(self)

    async def __aenter__(self) -> SandboxSession:
        return self.session

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.release()


class SandboxManager:
    """Thin lifecycle facade routing sandbox operations to configured backends."""

    def __init__(
        self,
        backends: Mapping[str, SandboxBackend],
        default_backend: str,
    ) -> None:
        if not backends:
            raise ValueError("SandboxManager requires at least one backend.")
        if default_backend not in backends:
            raise ValueError(f"Default sandbox backend {default_backend!r} is not configured.")
        self._backends: dict[str, SandboxBackend] = dict(backends)
        self._default_backend = default_backend
        self._leases: set[int] = set()
        self._sessions: dict[int, SandboxSession] = {}

    @property
    def default_backend(self) -> str:
        return self._default_backend

    def backend_for(self, name: str | None = None) -> SandboxBackend:
        target = name or self._default_backend
        backend = self._backends.get(target)
        if backend is None:
            raise SandboxCapabilityError(f"Unknown sandbox backend {target!r}. Available: {sorted(self._backends)}.")
        return backend

    async def acquire(self, spec: SandboxSpec, *, backend: str | None = None) -> SandboxLease:
        chosen = self.backend_for(backend or spec.backend)
        session = await chosen.create(spec)
        lease = SandboxLease(manager=self, session=session, backend_name=chosen.name)
        lid = id(lease)
        self._leases.add(lid)
        self._sessions[lid] = session
        return lease

    async def acquire_group(
        self,
        specs: Sequence[SandboxSpec],
        *,
        backend: str | None = None,
    ) -> list[SandboxLease]:
        if not specs:
            return []
        chosen = self.backend_for(backend or specs[0].backend)
        create_group = getattr(chosen, "create_group", None)
        if callable(create_group):
            sessions = await create_group(specs)
        else:
            sessions = await asyncio.gather(*(chosen.create(spec) for spec in specs))
        leases: list[SandboxLease] = []
        for session in sessions:
            lease = SandboxLease(manager=self, session=session, backend_name=chosen.name)
            lid = id(lease)
            self._leases.add(lid)
            self._sessions[lid] = session
            leases.append(lease)
        return leases

    async def release(self, lease: SandboxLease) -> None:
        lid = id(lease)
        self._leases.discard(lid)
        self._sessions.pop(lid, None)
        lease._released = True
        await complete_cleanup(lease.session.terminate())

    async def checkpoint(
        self,
        session: SandboxSession,
        kind: SnapshotKind = SnapshotKind.FILESYSTEM,
        state_policy: SandboxStatePolicy | None = None,
    ) -> SnapshotRef:
        return await session.snapshot(kind, state_policy=state_policy)

    async def restore(
        self,
        snapshot: SnapshotRef,
        spec: SandboxSpec | None = None,
        *,
        state_policy: SandboxStatePolicy | None = None,
    ) -> SandboxLease:
        chosen = self.backend_for(snapshot.backend)
        session = await chosen.restore(snapshot, spec, state_policy=state_policy)
        lease = SandboxLease(manager=self, session=session, backend_name=chosen.name)
        lid = id(lease)
        self._leases.add(lid)
        self._sessions[lid] = session
        return lease

    async def branch(
        self,
        session: SandboxSession,
        *,
        state_policy: SandboxStatePolicy | None = None,
    ) -> SandboxLease:
        snapshot = await self.checkpoint(session, SnapshotKind.FILESYSTEM, state_policy=state_policy)
        try:
            return await self.restore(snapshot, state_policy=state_policy)
        finally:
            await self.delete_snapshot(snapshot)

    async def delete_snapshot(self, snapshot: SnapshotRef) -> None:
        chosen = self.backend_for(snapshot.backend)
        await chosen.delete_snapshot(snapshot)

    def sync(self, *, backend: str | None = None):
        from psrl.sandbox.sync import SyncSandboxManager

        return SyncSandboxManager(self, backend=backend)

    def snapshot(self) -> dict[str, float]:
        """Collect per-backend telemetry metrics when exposed by the backend."""
        out: dict[str, float] = {}
        for name, backend in self._backends.items():
            fn = getattr(backend, "snapshot", None)
            if callable(fn):
                for key, val in (fn() or {}).items():
                    out[f"{name}/{key}"] = float(val)
        return out

    def metrics_snapshot(self) -> dict[str, Any]:
        return {name: backend.snapshot() for name, backend in self._backends.items() if hasattr(backend, "snapshot")}

    def end_run(self) -> list[str]:
        return []

    async def shutdown(self) -> None:
        sessions = list(self._sessions.values())
        self._leases.clear()
        self._sessions.clear()
        if sessions:
            await asyncio.gather(*(s.terminate() for s in sessions), return_exceptions=True)
        for backend in self._backends.values():
            shutdown_fn = getattr(backend, "shutdown", None)
            if callable(shutdown_fn):
                await shutdown_fn()
