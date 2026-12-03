"""Verify gRPC SandboxClient preserves structured failure attribution and binary transfers."""

from __future__ import annotations

import asyncio
import socket

import pytest
from sandboxd._pb import sandbox_pb2 as pb
from sandboxd._pb import sandbox_pb2_grpc as pb_grpc
from sandboxd.client import ERROR_TRAILER_KEY, SandboxClient
from sandboxd.errors import (
    SandboxCommandTimeout,
    SandboxPathNotFound,
    SandboxSessionLost,
    SandboxTransportError,
)
from sandboxd.types import AgentEndpoint, SandboxHandle

import grpc


class _FakeControlServicer(pb_grpc.SandboxControlServicer):
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.exec_mode = "ok"

    async def Exec(self, request, context):
        if self.exec_mode == "command_timeout":
            detail = pb.ErrorDetail(code="command_timeout", sandbox_preserved=True)
            context.set_trailing_metadata(((ERROR_TRAILER_KEY, detail.SerializeToString()),))
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "stopped at its budget")
        if self.exec_mode == "session_lost":
            detail = pb.ErrorDetail(
                code="session_lost",
                exit_reason="oom",
                exit_code=137,
                state_error="OOMKilled",
            )
            context.set_trailing_metadata(((ERROR_TRAILER_KEY, detail.SerializeToString()),))
            await context.abort(grpc.StatusCode.NOT_FOUND, "sandbox gone")
        if self.exec_mode == "hang":
            await asyncio.sleep(5)
        return pb.ExecResponse(exit_code=0, stdout=f"ok:{request.command}", stderr="")

    async def WriteBytes(self, request, context):
        self.files[request.path] = bytes(request.data)
        return pb.Empty()

    async def ReadBytes(self, request, context):
        if request.path not in self.files:
            detail = pb.ErrorDetail(code="path_not_found")
            context.set_trailing_metadata(((ERROR_TRAILER_KEY, detail.SerializeToString()),))
            await context.abort(grpc.StatusCode.NOT_FOUND, f"missing {request.path}")
        return pb.ReadBytesResponse(data=self.files[request.path])


async def _start_fake_grpc(servicer: _FakeControlServicer):
    server = grpc.aio.server()
    pb_grpc.add_SandboxControlServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    return server, f"127.0.0.1:{port}"


def test_command_timeout_preserves_classification_and_flag():
    async def run():
        servicer = _FakeControlServicer()
        servicer.exec_mode = "command_timeout"
        server, addr = await _start_fake_grpc(servicer)
        async with SandboxClient(addr) as client:
            with pytest.raises(SandboxCommandTimeout) as caught:
                await client._exec(
                    SandboxHandle(backend="docker", sandbox_id="sb-1"),
                    AgentEndpoint(),
                    "sleep 30",
                    cwd=None,
                    env=None,
                    timeout_s=30,
                    silence_timeout_s=None,
                )
        await server.stop(grace=0)
        assert not isinstance(caught.value, SandboxTransportError)
        assert caught.value.sandbox_preserved is True

    asyncio.run(run())


def test_session_lost_carries_exit_attribution():
    async def run():
        servicer = _FakeControlServicer()
        servicer.exec_mode = "session_lost"
        server, addr = await _start_fake_grpc(servicer)
        async with SandboxClient(addr) as client:
            with pytest.raises(SandboxSessionLost) as caught:
                await client._exec(
                    SandboxHandle(backend="docker", sandbox_id="sb-9"),
                    AgentEndpoint(),
                    "echo hi",
                    cwd=None,
                    env=None,
                    timeout_s=5,
                    silence_timeout_s=None,
                )
        await server.stop(grace=0)
        assert caught.value.sandbox_id == "sb-9"
        assert caught.value.exit_reason == "oom"
        assert caught.value.exit_code == 137
        assert caught.value.state_error == "OOMKilled"

    asyncio.run(run())


def test_binary_read_write_and_path_not_found():
    async def run():
        servicer = _FakeControlServicer()
        server, addr = await _start_fake_grpc(servicer)
        handle = SandboxHandle(backend="docker", sandbox_id="sb-2")
        payload = b"\x00\x01\xff\xfebinary-payload\x00"
        async with SandboxClient(addr) as client:
            await client._write_bytes(handle, AgentEndpoint(), "/tmp/data.bin", payload)
            got = await client._read_bytes(handle, AgentEndpoint(), "/tmp/data.bin")
            assert got == payload
            with pytest.raises(SandboxPathNotFound):
                await client._read_bytes(handle, AgentEndpoint(), "/tmp/missing.bin")
        await server.stop(grace=0)

    asyncio.run(run())


def test_unreachable_service_is_a_transport_fault():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])

    async def run():
        async with SandboxClient(f"127.0.0.1:{port}") as client:
            with pytest.raises(SandboxTransportError):
                await client.contract()

    asyncio.run(run())


def test_silent_service_is_a_transport_fault():
    async def run_via_client():
        servicer = _FakeControlServicer()
        servicer.exec_mode = "hang"
        server, addr = await _start_fake_grpc(servicer)
        try:
            import sandboxd.client as client_mod

            orig_grace = client_mod.EXEC_REPLY_GRACE_S
            client_mod.EXEC_REPLY_GRACE_S = 0.05
            try:
                async with SandboxClient(addr) as client:
                    with pytest.raises(SandboxTransportError):
                        await client._exec(
                            SandboxHandle(backend="docker", sandbox_id="sb-hang"),
                            AgentEndpoint(),
                            "sleep 10",
                            cwd=None,
                            env=None,
                            timeout_s=0.1,
                            silence_timeout_s=None,
                        )
            finally:
                client_mod.EXEC_REPLY_GRACE_S = orig_grace
        finally:
            await server.stop(grace=0)

    asyncio.run(run_via_client())
