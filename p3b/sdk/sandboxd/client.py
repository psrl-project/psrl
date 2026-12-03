"""Async gRPC client and sandbox handle for sandboxd.

Control-plane RPCs travel over a persistent HTTP/2-multiplexed gRPC channel to
the control plane. Data-plane RPCs go directly to the in-sandbox execd agent
when present, or directly to the hosting node's gRPC plane when agentless.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import Any

import grpc
from sandboxd._pb import sandbox_pb2 as pb
from sandboxd._pb import sandbox_pb2_grpc as pb_grpc
from sandboxd.errors import (
    SandboxCapabilityError,
    SandboxCapacityTimeout,
    SandboxCommandTimeout,
    SandboxError,
    SandboxOomError,
    SandboxPathNotFound,
    SandboxSessionLost,
    SandboxTransportError,
)
from sandboxd.types import (
    AgentEndpoint,
    Capabilities,
    ClassQuota,
    ExecMode,
    ExecResult,
    Feature,
    FleetReport,
    NodeReport,
    PauseMode,
    ProvisionStatus,
    QuotaReport,
    ResumeLevel,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
    SnapshotKind,
    SnapshotRef,
)

DEFAULT_ENDPOINT = "unix:///run/sandboxd.sock"

CALL_LIVENESS_S = 300.0
EXEC_REPLY_GRACE_S = 30.0
ERROR_TRAILER_KEY = "x-sandbox-error-bin"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024

_CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.keepalive_time_ms", 20_000),
    ("grpc.keepalive_timeout_ms", 10_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
)


def _normalize_target(address: str) -> str:
    """Normalize unix:// or host:port addresses to a gRPC channel target."""
    if address.startswith("unix://"):
        return address
    if "://" in address:
        return address
    return address


def _open_channel(address: str) -> grpc.aio.Channel:
    return grpc.aio.insecure_channel(_normalize_target(address), options=_CHANNEL_OPTIONS)


def _extract_error_detail(err: grpc.aio.AioRpcError) -> pb.ErrorDetail | None:
    try:
        trailing = err.trailing_metadata()
    except Exception:
        return None
    if not trailing:
        return None
    for key, value in trailing:
        if key == ERROR_TRAILER_KEY and isinstance(value, (bytes, bytearray)):
            detail = pb.ErrorDetail()
            try:
                detail.ParseFromString(bytes(value))
                return detail
            except Exception:
                return None
    return None


def _raise_rpc_error(err: grpc.aio.AioRpcError, *, sandbox_id: str = "") -> None:
    """Translate a gRPC AioRpcError and structured ErrorDetail into a typed SandboxError."""
    code = err.code()
    message = err.details() or str(err)
    detail = _extract_error_detail(err)
    wire_code = detail.code if detail is not None else ""

    if wire_code == "command_timeout":
        raise SandboxCommandTimeout(
            message,
            sandbox_preserved=bool(detail.sandbox_preserved) if detail is not None else True,
        ) from err
    if wire_code == "path_not_found":
        raise SandboxPathNotFound(message) from err
    if wire_code == "oom":
        raise SandboxOomError(message) from err
    if wire_code == "session_lost":
        raise SandboxSessionLost(
            message,
            sandbox_id=sandbox_id,
            exit_reason=detail.exit_reason if detail is not None else "",
            exit_code=detail.exit_code if (detail is not None and detail.HasField("exit_code")) else None,
            finished_at=detail.finished_at if detail is not None else "",
            state_error=detail.state_error if detail is not None else "",
        ) from err
    if wire_code in ("capacity_timeout", "cannot_admit"):
        raise SandboxCapacityTimeout(message) from err
    if wire_code == "capability_unsupported":
        raise SandboxCapabilityError(message) from err
    if wire_code == "transport":
        raise SandboxTransportError(message) from err

    if code in (grpc.StatusCode.RESOURCE_EXHAUSTED, grpc.StatusCode.FAILED_PRECONDITION):
        raise SandboxCapacityTimeout(message) from err
    if code == grpc.StatusCode.UNIMPLEMENTED:
        raise SandboxCapabilityError(message) from err
    if code == grpc.StatusCode.NOT_FOUND:
        raise SandboxSessionLost(message, sandbox_id=sandbox_id) from err
    if code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.CANCELLED):
        raise SandboxTransportError(message) from err
    raise SandboxError(message) from err


def _exec_liveness(timeout_s: float | None) -> float | None:
    return None if timeout_s is None else timeout_s + EXEC_REPLY_GRACE_S


class Sandbox:
    """Live sandbox handle bound to a SandboxClient."""

    def __init__(
        self,
        client: SandboxClient,
        handle: SandboxHandle,
        capabilities: Capabilities,
        agent: AgentEndpoint,
        *,
        warm_start: bool = False,
    ) -> None:
        self._client = client
        self.handle = handle
        self.capabilities = capabilities
        self.agent = agent
        self.warm_start = warm_start
        self._released = False

    @property
    def sandbox_id(self) -> str:
        return self.handle.sandbox_id

    @property
    def node_id(self) -> str:
        return self.handle.node_id

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        silence_timeout_s: float | None = None,
    ) -> ExecResult:
        return await self._client._exec(
            self.handle,
            self.agent,
            command,
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            silence_timeout_s=silence_timeout_s,
        )

    async def read_bytes(self, path: str) -> bytes:
        return await self._client._read_bytes(self.handle, self.agent, path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self._client._write_bytes(self.handle, self.agent, path, data)

    async def status(self) -> SandboxStatus:
        return await self._client._status(self.handle)

    async def snapshot(self, kind: SnapshotKind = SnapshotKind.FILESYSTEM) -> SnapshotRef:
        return await self._client._snapshot(self.handle, kind)

    async def pause(self, mode: PauseMode = PauseMode.HIBERNATE) -> None:
        await self._client._pause(self.handle, mode)

    async def resume(self) -> None:
        await self._client._resume(self.handle)

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._client._release(self.handle)

    async def __aenter__(self) -> Sandbox:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.release()


def _default_agent_factory() -> Callable[[AgentEndpoint], Any]:
    """Build direct HTTP execd runners for agent-backed sandboxes."""
    from sandboxd.execd import execd_agent_factory

    return execd_agent_factory()


class SandboxClient:
    """Async HTTP/2-multiplexed gRPC client for sandboxd."""

    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        *,
        callback_target: str = "",
        agent_factory: Callable[[AgentEndpoint], Any] | None = None,
        pool_size: int = 8,
    ) -> None:
        del pool_size  # HTTP/2 multiplexes concurrent streams over a single channel.
        self._endpoint = endpoint
        self._callback_target = callback_target
        self._channel: grpc.aio.Channel | None = None
        self._stub: pb_grpc.SandboxControlStub | None = None
        self._node_channels: dict[str, tuple[grpc.aio.Channel, pb_grpc.SandboxNodeStub]] = {}
        self._agent_factory = agent_factory if agent_factory is not None else _default_agent_factory()

    def _control_stub(self) -> pb_grpc.SandboxControlStub:
        if self._stub is None:
            self._channel = _open_channel(self._endpoint)
            self._stub = pb_grpc.SandboxControlStub(self._channel)
        return self._stub

    def _node_stub(self, address: str) -> pb_grpc.SandboxNodeStub:
        entry = self._node_channels.get(address)
        if entry is None:
            ch = _open_channel(address)
            stub = pb_grpc.SandboxNodeStub(ch)
            self._node_channels[address] = (ch, stub)
            return stub
        return entry[1]

    async def create(self, spec: SandboxSpec) -> Sandbox:
        req = pb.CreateRequest(spec=_spec_to_proto(spec), callback_target=self._callback_target)
        try:
            resp = await self._control_stub().Create(req)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return self._sandbox_from_proto(resp)

    async def create_group(self, specs: Sequence[SandboxSpec]) -> list[Sandbox]:
        req = pb.CreateGroupRequest(
            specs=[_spec_to_proto(s) for s in specs],
            callback_target=self._callback_target,
        )
        try:
            resp = await self._control_stub().CreateGroup(req)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return [self._sandbox_from_proto(m) for m in resp.members]

    async def restore(self, snapshot: SnapshotRef, spec: SandboxSpec | None = None) -> Sandbox:
        req = pb.RestoreRequest(
            snapshot=_snapshot_to_proto(snapshot),
            spec=_spec_to_proto(spec) if spec is not None else None,
            callback_target=self._callback_target,
        )
        try:
            resp = await self._control_stub().Restore(req)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return self._sandbox_from_proto(resp)

    async def delete_snapshot(self, snapshot: SnapshotRef) -> None:
        try:
            await self._control_stub().DeleteSnapshot(_snapshot_to_proto(snapshot), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)

    async def fleet(self) -> FleetReport:
        try:
            reply = await self._control_stub().Fleet(pb.Empty(), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return FleetReport(
            nodes=tuple(
                NodeReport(
                    node_id=n.node_id,
                    backends=tuple(b.name for b in n.backends),
                    live_sandboxes=int(n.live_sandboxes),
                    cpu_used_pct=float(n.cpu_used_pct),
                    mem_used_pct=float(n.mem_used_pct),
                    gpu_free=int(n.gpu_free),
                    draining=bool(n.draining),
                )
                for n in reply.nodes
            ),
            drained_nodes=int(reply.drained_nodes),
            reservations_open=int(reply.reservations_open),
            capacity_exhausted=int(reply.capacity_exhausted),
            no_candidate=int(reply.no_candidate),
            locality_hit_ratio=float(reply.locality_hit_ratio),
        )

    async def fleet_detail(self) -> dict[str, Any]:
        try:
            reply = await self._control_stub().Fleet(pb.Empty(), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "backends": [b.name for b in n.backends],
                    "live_sandboxes": int(n.live_sandboxes),
                    "cpu_used_pct": float(n.cpu_used_pct),
                    "mem_used_pct": float(n.mem_used_pct),
                    "gpu_free": int(n.gpu_free),
                    "draining": bool(n.draining),
                    "envelope": _headroom_dict(n.envelope),
                    "class_headroom": {k: _headroom_dict(v) for k, v in n.class_headroom.items()},
                    "granted": _headroom_dict(n.granted),
                    "observed": _headroom_dict(n.observed),
                    "throttled_pct": float(n.throttled_pct),
                }
                for n in reply.nodes
            ],
            "drained_nodes": int(reply.drained_nodes),
            "reservations_open": int(reply.reservations_open),
            "capacity_exhausted": int(reply.capacity_exhausted),
            "no_candidate": int(reply.no_candidate),
            "locality_hit_ratio": float(reply.locality_hit_ratio),
        }

    async def diagnostics(self) -> dict[str, Any]:
        try:
            reply = await self._control_stub().ServiceDiagnostics(pb.Empty(), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return {
            "renew": {
                "attempts": int(reply.renew.attempts),
                "failures": int(reply.renew.failures),
                "nodes_targeted": int(reply.renew.nodes_targeted),
                "last_duration_ms": float(reply.renew.last_duration_ms),
            },
            "fleet": {
                "live_nodes": int(reply.fleet.live_nodes),
                "stale_nodes": int(reply.fleet.stale_nodes),
                "records": int(reply.fleet.records),
            },
            "nodes": {
                nid: {
                    "live_sandboxes": int(nd.live_sandboxes),
                    "last_report_age_s": float(nd.last_report_age_s),
                    "draining": bool(nd.draining),
                    "diagnostics": dict(nd.diagnostics),
                }
                for nid, nd in reply.nodes.items()
            },
        }

    async def contract(self) -> dict[str, float]:
        try:
            reply = await self._control_stub().Contract(pb.Empty(), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return {
            "owner_heartbeat_interval_s": float(reply.owner_heartbeat_interval_s),
            "owner_silence_ttl_s": float(reply.owner_silence_ttl_s),
            "owner_lease_s": float(reply.owner_lease_s),
            "sweep_interval_s": float(reply.sweep_interval_s),
            "reservation_ttl_s": float(reply.reservation_ttl_s),
            "runtime_probe_interval_s": float(reply.runtime_probe_interval_s),
        }

    async def provision_status(self, ticket: str) -> ProvisionStatus:
        try:
            reply = await self._control_stub().ProvisionStatus(
                pb.ProvisionStatusRequest(ticket=ticket),
                timeout=CALL_LIVENESS_S,
            )
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return ProvisionStatus(
            state=reply.state or "unknown",
            elapsed_s=float(reply.elapsed_s),
            since_progress_s=float(reply.since_progress_s),
        )

    async def quota(self) -> QuotaReport:
        try:
            reply = await self._control_stub().Quota(pb.Empty(), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)
        return QuotaReport(
            classes={
                name: ClassQuota(
                    guaranteed_share=float(entry.guaranteed_share),
                    max_share=float(entry.max_share),
                    granted_memory_mb=int(entry.granted.memory_mb),
                    headroom_memory_mb=int(entry.headroom.memory_mb),
                    queued=int(entry.queued),
                )
                for name, entry in reply.classes.items()
            }
        )

    async def renew_owner(self, owner: str) -> None:
        try:
            await self._control_stub().RenewOwner(pb.RenewOwnerRequest(owner=owner), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err)

    async def close(self) -> None:
        node_channels, self._node_channels = self._node_channels, {}
        for ch, _ in node_channels.values():
            await ch.close()
        if self._channel is not None:
            ch, self._channel, self._stub = self._channel, None, None
            await ch.close()
        close_factory = getattr(self._agent_factory, "close", None)
        if close_factory is not None:
            await close_factory()

    async def __aenter__(self) -> SandboxClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    # -- Internal helpers ------------------------------------------------------

    async def _release(self, handle: SandboxHandle) -> None:
        try:
            await self._control_stub().Release(_handle_to_proto(handle), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)

    async def _status(self, handle: SandboxHandle) -> SandboxStatus:
        try:
            reply = await self._control_stub().Status(_handle_to_proto(handle), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)
        return _status_from_proto(reply.status)

    async def _pause(self, handle: SandboxHandle, mode: PauseMode) -> None:
        try:
            await self._control_stub().Pause(
                pb.PauseRequest(handle=_handle_to_proto(handle), mode=_pause_mode_to_proto(mode)),
                timeout=CALL_LIVENESS_S,
            )
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)

    async def _resume(self, handle: SandboxHandle) -> None:
        try:
            await self._control_stub().Resume(_handle_to_proto(handle), timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)

    async def _snapshot(self, handle: SandboxHandle, kind: SnapshotKind) -> SnapshotRef:
        try:
            ref = await self._control_stub().Snapshot(
                pb.SnapshotRequest(handle=_handle_to_proto(handle), kind=_snapshot_kind_to_proto(kind)),
                timeout=CALL_LIVENESS_S,
            )
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)
        return SnapshotRef(
            backend=ref.backend,
            snapshot_id=ref.snapshot_id,
            kind=_snapshot_kind_from_proto(ref.kind),
            resume_level=_resume_level_from_proto(ref.resume_level),
            metadata=dict(ref.metadata),
        )

    async def _exec(
        self,
        handle: SandboxHandle,
        agent: AgentEndpoint,
        command: str,
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout_s: float | None,
        silence_timeout_s: float | None,
    ) -> ExecResult:
        runner = self._agent_factory(agent)
        if runner is not None:
            reply = await runner(
                "exec",
                {
                    "backend": handle.backend,
                    "sandbox_id": handle.sandbox_id,
                    "node_id": handle.node_id,
                    "command": command,
                    "cwd": cwd,
                    "env": dict(env or {}),
                    "timeout_s": timeout_s,
                    "silence_timeout_s": silence_timeout_s,
                },
                timeout_s=_exec_liveness(timeout_s),
            )
            if agent.node_plane and not agent.data_plane:
                await self._touch(agent, handle)
            return ExecResult(
                exit_code=int(reply["exit_code"]),
                stdout=reply.get("stdout", ""),
                stderr=reply.get("stderr", ""),
                truncated=bool(reply.get("truncated", False)),
            )

        req = pb.ExecRequest(
            handle=_handle_to_proto(handle),
            command=command,
            cwd=cwd or "",
            env=dict(env or {}),
        )
        if timeout_s is not None:
            req.timeout_s = timeout_s
        if silence_timeout_s is not None:
            req.silence_timeout_s = silence_timeout_s

        stub = self._node_stub(agent.data_plane) if agent.data_plane else self._control_stub()
        try:
            resp = await stub.Exec(req, timeout=_exec_liveness(timeout_s))
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)
        return ExecResult(
            exit_code=int(resp.exit_code),
            stdout=resp.stdout,
            stderr=resp.stderr,
            truncated=bool(resp.truncated),
        )

    async def _read_bytes(self, handle: SandboxHandle, agent: AgentEndpoint, path: str) -> bytes:
        runner = self._agent_factory(agent)
        if runner is not None:
            import base64

            reply = await runner(
                "read_bytes",
                {"backend": handle.backend, "sandbox_id": handle.sandbox_id, "node_id": handle.node_id, "path": path},
                timeout_s=CALL_LIVENESS_S,
            )
            return base64.b64decode(reply["data"])

        req = pb.ReadBytesRequest(handle=_handle_to_proto(handle), path=path)
        stub = self._node_stub(agent.data_plane) if agent.data_plane else self._control_stub()
        try:
            resp = await stub.ReadBytes(req, timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)
        return bytes(resp.data)

    async def _write_bytes(self, handle: SandboxHandle, agent: AgentEndpoint, path: str, data: bytes) -> None:
        runner = self._agent_factory(agent)
        if runner is not None:
            import base64

            await runner(
                "write_bytes",
                {
                    "backend": handle.backend,
                    "sandbox_id": handle.sandbox_id,
                    "node_id": handle.node_id,
                    "path": path,
                    "data": base64.b64encode(data).decode(),
                },
                timeout_s=CALL_LIVENESS_S,
            )
            return

        req = pb.WriteBytesRequest(handle=_handle_to_proto(handle), path=path, data=bytes(data))
        stub = self._node_stub(agent.data_plane) if agent.data_plane else self._control_stub()
        try:
            await stub.WriteBytes(req, timeout=CALL_LIVENESS_S)
        except grpc.aio.AioRpcError as err:
            _raise_rpc_error(err, sandbox_id=handle.sandbox_id)

    async def _touch(self, agent: AgentEndpoint, handle: SandboxHandle) -> None:
        if not agent.node_plane:
            return
        try:
            await self._node_stub(agent.node_plane).Touch(_handle_to_proto(handle), timeout=CALL_LIVENESS_S)
        except Exception:
            pass

    def _sandbox_from_proto(self, resp: pb.CreateResponse) -> Sandbox:
        return Sandbox(
            self,
            SandboxHandle(
                backend=resp.handle.backend,
                sandbox_id=resp.handle.sandbox_id,
                node_id=resp.handle.node_id,
            ),
            Capabilities(
                features=frozenset(
                    f for f in (_feature_from_proto(x) for x in resp.capabilities.features) if f is not None
                ),
                resume_level=_resume_level_from_proto(resp.capabilities.resume_level),
                pause_modes=frozenset(
                    m for m in (_pause_mode_from_proto(x) for x in resp.capabilities.pause_modes) if m is not None
                ),
            ),
            AgentEndpoint(
                address=resp.agent.address,
                data_plane=resp.agent.data_plane,
                node_plane=resp.agent.node_plane,
                headers=dict(resp.agent.headers),
                callback_host_alias=resp.agent.callback_host_alias or None,
                callback_port=int(resp.agent.callback_port) if resp.agent.callback_port else None,
            ),
            warm_start=bool(resp.warm_start),
        )


# -- Protobuf conversion helpers -----------------------------------------------

_FEATURE_TO_PROTO = {
    Feature.FREEZE: pb.FREEZE,
    Feature.HIBERNATE: pb.HIBERNATE,
    Feature.FILESYSTEM_SNAPSHOT: pb.FILESYSTEM_SNAPSHOT,
    Feature.FULL_STATE_SNAPSHOT: pb.FULL_STATE_SNAPSHOT,
    Feature.RESTORE: pb.RESTORE,
    Feature.NATIVE_FORK: pb.NATIVE_FORK,
    Feature.HOST_MOUNT: pb.HOST_MOUNT,
    Feature.RESUME_ANYWHERE: pb.RESUME_ANYWHERE,
    Feature.WARM_POOL: pb.WARM_POOL,
    Feature.IMAGE_ON_DEMAND: pb.IMAGE_ON_DEMAND,
    Feature.IMAGE_BLOCK_DELIVERY: pb.IMAGE_BLOCK_DELIVERY,
    Feature.TEMPLATE_BUILD: pb.TEMPLATE_BUILD,
    Feature.VOLUME: pb.VOLUME,
    Feature.EGRESS_POLICY: pb.EGRESS_POLICY,
    Feature.CREDENTIAL_INJECTION: pb.CREDENTIAL_INJECTION,
    Feature.ISOLATION_RUNTIME: pb.ISOLATION_RUNTIME,
}
_PROTO_TO_FEATURE = {v: k for k, v in _FEATURE_TO_PROTO.items()}


def _feature_from_proto(val: int) -> Feature | None:
    return _PROTO_TO_FEATURE.get(val)


def _resume_level_to_proto(level: ResumeLevel | None) -> int:
    if level == ResumeLevel.FILESYSTEM:
        return pb.FILESYSTEM
    if level == ResumeLevel.FULL_STATE:
        return pb.FULL_STATE
    return pb.RESUME_LEVEL_UNSPECIFIED


def _resume_level_from_proto(val: int) -> ResumeLevel | None:
    if val == pb.FILESYSTEM:
        return ResumeLevel.FILESYSTEM
    if val == pb.FULL_STATE:
        return ResumeLevel.FULL_STATE
    return None


def _pause_mode_to_proto(mode: PauseMode) -> int:
    return pb.PAUSE_FREEZE if mode == PauseMode.FREEZE else pb.PAUSE_HIBERNATE


def _pause_mode_from_proto(val: int) -> PauseMode | None:
    if val == pb.PAUSE_FREEZE:
        return PauseMode.FREEZE
    if val == pb.PAUSE_HIBERNATE:
        return PauseMode.HIBERNATE
    return None


def _snapshot_kind_to_proto(kind: SnapshotKind) -> int:
    return pb.SNAPSHOT_FULL_STATE if kind == SnapshotKind.FULL_STATE else pb.SNAPSHOT_FILESYSTEM


def _snapshot_kind_from_proto(val: int) -> SnapshotKind:
    return SnapshotKind.FULL_STATE if val == pb.SNAPSHOT_FULL_STATE else SnapshotKind.FILESYSTEM


def _status_from_proto(val: int) -> SandboxStatus:
    return {
        pb.RUNNING: SandboxStatus.RUNNING,
        pb.PAUSED: SandboxStatus.PAUSED,
        pb.EXITED: SandboxStatus.EXITED,
        pb.TERMINATED: SandboxStatus.TERMINATED,
    }.get(val, SandboxStatus.TERMINATED)


def _handle_to_proto(handle: SandboxHandle) -> pb.SandboxHandle:
    return pb.SandboxHandle(backend=handle.backend, sandbox_id=handle.sandbox_id, node_id=handle.node_id)


def _snapshot_to_proto(ref: SnapshotRef) -> pb.SnapshotRef:
    return pb.SnapshotRef(
        backend=ref.backend,
        snapshot_id=ref.snapshot_id,
        kind=_snapshot_kind_to_proto(ref.kind),
        resume_level=_resume_level_to_proto(ref.resume_level),
        metadata={k: str(v) for k, v in ref.metadata.items()},
    )


def _spec_to_proto(spec: SandboxSpec) -> pb.SandboxSpec:
    kind = pb.Source.IMAGE if spec.source.kind == "image" else pb.Source.TEMPLATE
    resources = pb.Resources()
    if spec.resources.cpu_count is not None:
        resources.cpu_count = spec.resources.cpu_count
    if spec.resources.memory_mb is not None:
        resources.memory_mb = spec.resources.memory_mb
    if spec.resources.disk_mb is not None:
        resources.disk_mb = spec.resources.disk_mb
    if spec.resources.gpu_count is not None:
        resources.gpu_count = spec.resources.gpu_count

    exec_mode = pb.EXEC_MODE_UNSPECIFIED
    if spec.exec_mode == ExecMode.PERSISTENT:
        exec_mode = pb.PERSISTENT
    elif spec.exec_mode == ExecMode.ONE_SHOT:
        exec_mode = pb.ONE_SHOT

    out = pb.SandboxSpec(
        source=pb.Source(kind=kind, reference=spec.source.reference),
        resources=resources,
        resource_class=spec.resource_class,
        workflow_id=spec.workflow_id or "",
        idempotency_key=spec.idempotency_key or "",
        env=dict(spec.env),
        metadata=dict(spec.metadata),
        workdir=spec.workdir or "",
        exec_mode=exec_mode,
        required_features=[_FEATURE_TO_PROTO[f] for f in sorted(spec.required_features, key=lambda x: x.value)],
        required_resume_level=_resume_level_to_proto(spec.required_resume_level),
        backend=spec.backend or "",
        lifetime_s=int(spec.lifetime_s) if spec.lifetime_s is not None else 0,
        mounts=[pb.Mount(source=m.source, target=m.target, read_only=m.read_only) for m in spec.mounts],
    )
    for name, values in spec.backend_options.items():
        out.backend_options[name].values.update(values)
    return out


def _headroom_dict(h: pb.Headroom) -> dict[str, int]:
    return {
        "memory_mb": int(h.memory_mb),
        "cpu_millis": int(h.cpu_millis),
        "gpu_count": int(h.gpu_count),
        "disk_mb": int(h.disk_mb),
    }
