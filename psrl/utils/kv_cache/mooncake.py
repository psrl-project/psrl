"""
Own the dedicated Mooncake Master and the embedded worker configuration.
"""

import asyncio
import atexit
import hashlib
import json
import logging
import os
import socket
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import aiohttp
import psutil

from psrl.utils.kv_cache.backend import KVCacheBackend
from psrl.utils.kv_cache.config import MooncakeConfig
from psrl.utils.kv_cache.mooncake_install import MOONCAKE_VERSION
from psrl.utils.kv_cache.process import allocate_node_ports, spawn_process, stop_process

psrl_logger = logging.getLogger(__file__)

CONFIG_PATH = "MOONCAKE_CONFIG_PATH"


def available_memory() -> int:
    """
    Bound host availability by the container memory limit when present.
    """
    available = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    for limit, usage in (
        (root / "memory.max", root / "memory.current"),
        (root / "memory/memory.limit_in_bytes", root / "memory/memory.usage_in_bytes"),
    ):
        if limit.is_file() and usage.is_file():
            value = limit.read_text().strip()
            if value.isdigit():
                available = min(available, max(0, int(value) - int(usage.read_text())))
    return available


def allocate_ports(port: int) -> tuple[int, int]:
    """
    Reserve both loopback ports together and check ownership again after spawn.
    """
    with socket.socket() as rpc, socket.socket() as admin:
        rpc.bind(("127.0.0.1", port))
        admin.bind(("127.0.0.1", 0))
        return rpc.getsockname()[1], admin.getsockname()[1]


class MooncakeRuntime:
    """
    Manage one Master per rollout actor. Never attach to an existing endpoint.
    """

    def __init__(self, config: MooncakeConfig) -> None:
        self.config = config
        self.process: subprocess.Popen | None = None
        self.admin_port = 0
        self.config_path: Path | None = None
        self._owner = os.getpid()
        self._segments: set[str] = set()

    def require_process(self) -> subprocess.Popen:
        if os.getpid() != self._owner or self.process is None or self.process.poll() is not None:
            raise RuntimeError("The dedicated Mooncake Master is absent or has exited. Restart the rollout actor.")
        return self.process

    def _owns_ports(self) -> bool:
        process = self.require_process()
        listeners = {
            (conn.laddr.ip, conn.laddr.port)
            for conn in psutil.Process(process.pid).net_connections(kind="tcp")
            if conn.status == psutil.CONN_LISTEN
        }
        return {("127.0.0.1", self.config.port), ("127.0.0.1", self.admin_port)} <= listeners

    async def _admin(self, path: str) -> bytes:
        if not self._owns_ports():
            raise RuntimeError("The Mooncake RPC or admin listener does not belong to this rollout actor.")
        timeout = aiohttp.ClientTimeout(total=3)
        async with aiohttp.ClientSession(timeout=timeout) as client:
            url = f"http://127.0.0.1:{self.admin_port}/{path}"
            async with client.get(url, allow_redirects=False) as response:
                if response.status != 200:
                    raise RuntimeError(f"Mooncake {path!r} returned HTTP {response.status}.")
                return await response.read()

    async def _await_ready(self) -> None:
        while True:
            if self._owns_ports():
                try:
                    health = json.loads(await self._admin("health"))
                    if health.get("status") == "ok" and health.get("role") == "leader" and health.get("service_ready"):
                        version = json.loads(await self._admin("version"))["display_version"].split()[0]
                        if version != MOONCAKE_VERSION:
                            raise RuntimeError(f"Expected Mooncake Master {MOONCAKE_VERSION}, got {version!r}.")
                        return
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
            await asyncio.sleep(0.1)

    async def start(self, log_dir: str, model: str, replica: int, *, replicas: int = 1) -> None:
        """
        Publish the worker config inside the Ray actor before vLLM spawns any children.
        """
        from psrl.utils.kv_cache.mooncake_install import check_mooncake_installation

        if not self.config.enable or self.process is not None or CONFIG_PATH in os.environ:
            raise RuntimeError("Mooncake requires a fresh actor with no preconfigured MOONCAKE_CONFIG_PATH.")
        segment, buffer = self.config.memory_budget(1)
        available = available_memory()
        if segment + buffer > available:
            raise MemoryError(f"Mooncake requires {segment + buffer} bytes but only {available} bytes are available.")
        master = check_mooncake_installation()["master"]
        root = Path(self.config.runtime_dir or log_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if replicas > 1:
            _, (rpc, self.admin_port) = allocate_node_ports(2)
        else:
            rpc, self.admin_port = allocate_ports(self.config.port)
        directory = Path(tempfile.mkdtemp(prefix=f"mooncake-r{replica}-", dir=root))
        model_id = hashlib.sha256(model.encode()).hexdigest()[:12]
        self.config = replace(
            self.config,
            master_server_address=f"127.0.0.1:{rpc}",
            cache_prefix=f"{self.config.cache_prefix}-{model_id}-tp1-{directory.name}",
        )
        log_path = directory / "master.log"
        self.config_path = directory / "store.json"
        argv = [
            "setpriv",
            "--pdeathsig",
            "TERM",
            "--",
            master,
            "--rpc_address=127.0.0.1",
            f"--rpc_port={rpc}",
            "--metrics_host=127.0.0.1",
            f"--metrics_port={self.admin_port}",
            "--enable_metric_reporting=false",
            "--enable_offload=false",
        ]
        try:
            self.process = spawn_process(argv, str(log_path), "Mooncake Master")
            atexit.register(self.stop)
            await asyncio.wait_for(self._await_ready(), self.config.startup_timeout_s)
            temporary = self.config_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.config.store_config()))
            temporary.replace(self.config_path)
            if CONFIG_PATH in os.environ:
                raise RuntimeError("Another Mooncake runtime owns this process environment.")
            os.environ[CONFIG_PATH] = str(self.config_path)
        except BaseException:
            psrl_logger.exception(f"[Mooncake] Master startup failed. Check {str(log_path)!r}.")
            self.stop()
            raise
        psrl_logger.info(
            f"[Mooncake] Started Master {MOONCAKE_VERSION} pid={self.process.pid} for MooncakeStoreConnector "
            f"with protocol={self.config.protocol!r}, ranks=1, segment_bytes={segment}, "
            f"buffer_bytes={buffer}, save_decode_cache={self.config.save_decode_cache}, log={str(log_path)!r}."
        )

    async def verify_store(self, *, empty: bool = False) -> None:
        """
        Refuse reset when the worker config or the set of contributing segments changes.
        """
        path = self.config_path
        if (
            path is None
            or os.environ.get(CONFIG_PATH) != str(path)
            or json.loads(path.read_text()) != self.config.store_config()
        ):
            raise RuntimeError("Mooncake worker configuration is missing or changed.")
        details = json.loads(await self._admin("get_segments_detail"))["segments"]
        segments = {entry["segment_id"] for entry in details}
        clients = {entry["client_id"] for entry in details}
        if len(clients) != 1 or (self._segments and self._segments != segments):
            raise RuntimeError("Expected a single dedicated Mooncake worker with unchanged segments.")
        capacity, _ = self.config.memory_budget(1)
        if (
            any(entry["status"] != "OK" for entry in details)
            or sum(entry["size_bytes"] for entry in details) != capacity
        ):
            raise RuntimeError("The mounted Mooncake segment is unhealthy or differs from the requested capacity.")
        self._segments = segments
        # The connector ACK alone cannot detect a negative native return code.
        if empty and await self._admin("get_all_keys"):
            raise RuntimeError("Mooncake still contains keys after reset. Refusing to resume generation.")

    async def watch(self) -> None:
        while True:
            await asyncio.sleep(1)
            self.require_process()

    def stop(self) -> None:
        """
        Reap only the child started here. Retain its log for diagnosis.
        """
        if os.getpid() != self._owner:
            return
        atexit.unregister(self.stop)
        if self.process is not None:
            stop_process(self.process, "Mooncake Master")
            self.process = None
        if self.config_path is not None:
            if os.environ.get(CONFIG_PATH) == str(self.config_path):
                del os.environ[CONFIG_PATH]
            self.config_path.unlink(missing_ok=True)
            self.config_path.with_suffix(".tmp").unlink(missing_ok=True)
            self.config_path = None


class MooncakeBackend(KVCacheBackend):
    """Fence vLLM transfers before changing the dedicated Store's shared key space."""

    name = "mooncake"
    requires_barrier = True

    def __init__(self, config: MooncakeConfig, *, log_dir: str, model: str, replica: int, replicas: int = 1) -> None:
        if not config.enable:
            raise ValueError("MooncakeBackend requires an enabled configuration.")
        self.runtime = MooncakeRuntime(config)
        self.drain_timeout_s = config.drain_timeout_s
        self._log_dir = log_dir
        self._model = model
        self._replica = replica
        self._replicas = replicas

    @property
    def config(self) -> MooncakeConfig:
        return self.runtime.config

    async def start(self) -> None:
        await self.runtime.start(self._log_dir, self._model, self._replica, replicas=self._replicas)

    def get_engine_kwargs(self) -> dict:
        return self.config.to_engine_kwargs()

    def configure_engine(self, vllm_config) -> None:
        parallel = vllm_config.parallel_config
        offload = vllm_config.offload_config
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or parallel.distributed_executor_backend != "mp"
            or offload.uva.cpu_offload_gb
            or offload.prefetch.offload_group_size
        ):
            raise ValueError("Mooncake requires one local vLLM rank without weight offloading.")

    def require_healthy(self) -> None:
        self.runtime.require_process()

    async def watch(self) -> None:
        await self.runtime.watch()

    async def drain(self, engine, *, require_empty: bool = False) -> None:
        await self.runtime.verify_store()
        timeout = self.drain_timeout_s
        ack = await asyncio.wait_for(
            engine.engine_core.call_utility_async("psrl_drain_mooncake", str(self.runtime.config_path), timeout),
            timeout,
        )
        if ack is not True:
            raise RuntimeError("Mooncake did not acknowledge the lookup and transfer drain.")
        if require_empty:
            await self.runtime.verify_store(empty=True)

    async def invalidate(self, engine, *, reset_connector: bool, weight_update: bool) -> None:
        if weight_update and not reset_connector:
            raise ValueError("Mooncake weight updates require a full connector reset.")
        # A reset clears every key on this Master, so verify ownership on both sides of the call.
        await self.runtime.verify_store()
        ack = await asyncio.wait_for(engine.reset_prefix_cache(reset_connector=reset_connector), self.drain_timeout_s)
        if ack is not True:
            raise RuntimeError("Mooncake or GPU prefix cache reset failed.")
        await self.runtime.verify_store(empty=reset_connector)

    async def close(self) -> None:
        self.runtime.stop()
