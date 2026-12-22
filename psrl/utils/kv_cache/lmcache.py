"""
Own LMCache's node-local MP server and its coordinator and peer operations.
"""

import asyncio
import logging
import os
import time
from typing import NamedTuple

import aiohttp

from psrl.utils.kv_cache.backend import KVCacheBackend
from psrl.utils.kv_cache.config import LMCacheConfig
from psrl.utils.kv_cache.process import allocate_node_ports
from psrl.utils.kv_cache.runtime import LMCacheMPRuntime

psrl_logger = logging.getLogger(__file__)

_MANAGEMENT_TIMEOUT_S = 30.0
PEER_REGISTRY_TTL_S = 5.0
_PREFETCH_POLL_INTERVAL_S = 0.2
_PREFETCH_TIMEOUT_S = 60.0


class _Peer(NamedTuple):
    """A restarted MP server can reuse both its instance ID and its port."""

    url: str
    registration_time: float | None


class LMCacheBackend(KVCacheBackend):
    """
    Manage the MP connector and the node-local L1 cache for one rollout replica.
    """

    name = "lmcache"

    def __init__(
        self, config: LMCacheConfig, *, log_dir: str = "", model: str = "", replica: int = 0, node_rank: int = 0
    ) -> None:
        if not config.enable:
            raise ValueError("LMCacheBackend requires an enabled LMCache configuration.")
        self.config = config
        self._log_path = os.path.join(log_dir, f"lmcache_server_{replica}_n{node_rank}.log")
        self._runtime: LMCacheMPRuntime | None = None
        self._http: aiohttp.ClientSession | None = None
        self.model_name = model
        self.kv_world_size: int | None = None

        # SMG can seed endpoints directly. The coordinator also groups nodes into replicas.
        self.peer_registry: dict[str, list[str]] = {}
        self._seeds: dict[str, list[str]] = {}
        self._replica_nodes: dict[str, dict[str, _Peer]] = {}
        self._replica_of_node: dict[str, str] = {}
        self._peer_registry_refreshed_at = 0.0
        self._prefetches: set[asyncio.Task[int]] = set()
        self.last_transfer_error = ""

    async def start(self) -> None:
        """
        Allocate node-local ports and wait for the MP server to accept requests.
        """
        if self._runtime is not None:
            return
        config = self.config
        try:
            import lmcache
        except ImportError:
            psrl_logger.error("[LMCache] Cannot import lmcache. Run bash scripts/install_lmcache.sh.")
        else:
            psrl_logger.info(
                f"[LMCache] version={getattr(lmcache, '__version__', 'unknown')}, "
                f"offload_size_gb={config.offload_size_gb}, chunk_size={config.chunk_size}, "
                f"hash_algorithm={config.hash_algorithm}, eviction_policy={config.eviction_policy}, "
                f"clear_on_weight_update={config.clear_on_weight_update}, multi_version_kv={config.multi_version_kv}, "
                f"gpu_pin_block_budget={config.gpu_pin_block_budget}, l2_adapters={len(config.l2_adapters or [])}, "
                f"p2p={config.p2p_transfer_engine if config.enable_p2p else 'off'}."
            )
        node_ip, ports = allocate_node_ports(3 if config.enable_p2p else 2)
        # P2P peers send lookups to the advertised node IP on the MP message queue port.
        config.server_host = node_ip if config.enable_p2p else "127.0.0.1"
        config.server_port, config.http_port = ports[:2]
        if config.enable_p2p or config.coordinator_event_reporting:
            config.http_host = "0.0.0.0"
            config.http_advertise_host = node_ip
        if config.enable_p2p:
            config.p2p_advertise_host = node_ip
            config.p2p_transfer_port = ports[2]

        runtime = LMCacheMPRuntime(config)
        await runtime.start(self._log_path)
        self.attach_runtime(runtime)

    def attach_runtime(self, runtime: LMCacheMPRuntime) -> None:
        """Take ownership of the running MP server for this node."""
        if self._runtime is not None and self._runtime is not runtime:
            raise RuntimeError("Close the current LMCache MP server before attaching another one.")
        self._runtime = runtime

    def get_engine_kwargs(self) -> dict:
        return self.config.to_engine_kwargs()

    def configure_engine(self, vllm_config) -> None:
        """
        Use the connector's rank fan-out when resolving token sequences to per-rank cache keys.
        """
        from lmcache.integration.vllm.lmcache_mp_connector import build_parallel_strategy_from_vllm_config

        strategy = build_parallel_strategy_from_vllm_config(vllm_config, self.config.n_servers)
        self.set_parallel_geometry(self.model_name, strategy.kv_world_size)

    def set_parallel_geometry(self, model_name: str, kv_world_size: int) -> None:
        """Use the same model and per-chunk rank count for lookup and migration."""
        if kv_world_size < 1:
            raise ValueError(f"Expected a positive LMCache KV world size, got {kv_world_size!r}.")
        self.model_name = model_name
        self.kv_world_size = kv_world_size

    async def after_weight_update(self) -> None:
        """
        Release obsolete pin groups on every weight update, including when version tags isolate cached KV.
        """
        if self.config.clear_on_weight_update:
            await self.clear()
        await self.release_pin_groups()

    async def close(self) -> None:
        """
        Close the management client and stop the owned MP process after engine shutdown.
        """
        try:
            pending = tuple(self._prefetches)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if self._http is not None:
                await self._http.close()
        finally:
            self._http = None
            if self._runtime is not None:
                self._runtime.stop()
                self._runtime = None

    @property
    def coordinator_url(self) -> str:
        return self.config.coordinator_url

    async def _request_url(self, method: str, url: str, payload: dict | None = None) -> dict | list:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_MANAGEMENT_TIMEOUT_S))
        async with self._http.request(method, url, json=payload) as resp:
            resp.raise_for_status()
            if not (await resp.read()).strip():
                return {}
            return await resp.json(content_type=None)

    async def _request(self, method: str, path: str) -> dict:
        if self._runtime is None:
            raise RuntimeError("Start the LMCache MP server before calling its management API.")
        result = await self._request_url(method, f"{self._runtime.base_url}{path}")
        if not isinstance(result, dict):
            raise ValueError(f"LMCache returned an invalid response for {path!r}.")
        return result

    async def clear(self) -> None:
        await self._request("POST", "/cache/clear")
        psrl_logger.info("[LMCache] Cleared MP server cache for this node.")

    async def release_pin_groups(self) -> dict:
        result = await self._request("DELETE", "/cache/l1/pins/groups")
        psrl_logger.info(f"[LMCache] Released {result.get('released', 0)} pin group(s) after a weight pull.")
        return result

    async def pin_group_stats(self) -> dict:
        return await self._request("GET", "/cache/l1/pins/stats")

    def set_peer_registry(self, registry: dict[str, list[str]]) -> None:
        """
        Seed peer endpoints discovered by SMG before the next coordinator refresh.
        """
        self._seeds.update(registry)
        self.peer_registry.update({key: urls for key, urls in registry.items() if key not in self._replica_of_node})

    @property
    def replica_nodes(self) -> dict[str, list[str]]:
        return {name: list(members) for name, members in self._replica_nodes.items()}

    @property
    def replica_registry(self) -> dict[str, list[str]]:
        return {name: [p.url for p in members.values()] for name, members in self._replica_nodes.items()}

    def _index_peers(self, instances: list) -> tuple[dict[str, dict[str, _Peer]], dict[str, str]]:
        """
        Resolve both replica IDs and node IDs to complete groups of distinct MP servers.
        """
        groups: dict[str, dict[str, _Peer]] = {}
        owners: dict[str, str] = {}
        counts: dict[str, set[str]] = {}
        for entry in instances:
            if not isinstance(entry, dict) or not entry.get("instance_id"):
                continue
            node = entry["instance_id"]
            metadata = entry.get("metadata") or {}
            if not isinstance(node, str) or not isinstance(metadata, dict):
                raise ValueError("Invalid LMCache node registration.")
            replica = metadata.get("replica_id") or node
            ip, port = entry.get("ip"), entry.get("http_port")
            if not isinstance(replica, str):
                raise ValueError(f"Invalid LMCache replica for {node!r}.")
            if not isinstance(ip, str) or not ip or type(port) is not int or not 0 < port <= 65535:
                continue
            members = groups.setdefault(replica, {})
            if node in owners or metadata.get("node_instance_id", node) != node:
                raise ValueError(f"Invalid LMCache peer registration for {node!r}.")
            owners[node] = replica
            members[node] = _Peer(f"http://{ip}:{port}", entry.get("registration_time"))
            if "replica_nnodes" in metadata:
                counts.setdefault(replica, set()).add(str(metadata["replica_nnodes"]))

        peers = {}
        local_nodes = max(self.config.n_servers, self.config.replica_nnodes)
        for replica, members in groups.items():
            size = len(members)
            complete = counts[replica] == {str(size)} if replica in counts else size >= local_nodes
            complete &= len({peer.url for peer in members.values()}) == size
            peers[replica] = dict(sorted(members.items())) if complete else {}
        return peers, owners

    async def refresh_peer_registry(self, max_age_s: float = PEER_REGISTRY_TTL_S) -> bool:
        """Return whether the coordinator confirmed this snapshot within the requested age."""
        if not self.config.coordinator_host:
            return False
        now = time.monotonic()
        if self._replica_nodes and now - self._peer_registry_refreshed_at < max_age_s:
            return True
        try:
            resp = await self._request_url("GET", f"{self.coordinator_url}/instances")
            instances = resp.get("instances") if isinstance(resp, dict) else resp
            if not isinstance(instances, list):
                raise ValueError("Invalid LMCache instance list.")
            peers, owners = self._index_peers(instances)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            psrl_logger.warning(f"[LMCache] Failed to refresh the peer registry with error {e!r}.")
            # The last good snapshot can still serve prefetches, but cannot authorize source deletion.
            return False

        self.peer_registry.clear()
        self.peer_registry.update(self._seeds)
        for node, replica in owners.items():
            members = peers[replica]
            self.peer_registry[node] = [members[node].url] if members else []
        self._replica_nodes = peers
        self._replica_of_node = owners
        self._peer_registry_refreshed_at = now
        return True

    def _replica_members(self, instance_id: str) -> dict[str, _Peer]:
        """Resolve a node or replica name to all nodes holding its KV shards."""
        return self._replica_nodes.get(self._replica_of_node.get(instance_id, instance_id), {})

    async def transfer_direct(
        self,
        tokens: list[int],
        src: tuple[str, str],
        dst: tuple[str, str],
        copy: bool = False,
        dst_model_version: int = -1,
    ) -> bool:
        """
        Warm every destination node's L1 from peers and optionally delete the source prefix.

        Args:
            tokens (list[int]): Full token sequence for the trajectory.
            src (tuple[str, str]): Source instance ID and tier from SMG.
            dst (tuple[str, str]): Destination instance ID and tier from SMG.
            copy (bool): Retain the source prefix after successful prefetch.
            dst_model_version (int): Destination version tag, or -1 to omit it.

        Returns:
            bool: True when every destination node has the complete prefix.
        """
        self.last_transfer_error = ""
        if not self.config.enable_p2p:
            self.last_transfer_error = "LMCache P2P is disabled."
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error}")
            return False
        assert tokens, "Expected at least one token for an LMCache transfer."
        if not self.model_name or self.kv_world_size is None:
            raise RuntimeError("Configure the LMCache parallel geometry before transfers.")

        confirmed = await self.refresh_peer_registry(max_age_s=PEER_REGISTRY_TTL_S if copy else 0)
        source = self._replica_members(src[0])
        target = self._replica_members(dst[0])
        if dst[0] in self._replica_nodes or dst[0] in self._replica_of_node:
            dst_urls = [peer.url for peer in target.values()]
        else:
            dst_urls = self.peer_registry.get(dst[0], [])
        if not isinstance(dst_urls, list) or not dst_urls or not all(isinstance(url, str) and url for url in dst_urls):
            self.last_transfer_error = f"Missing or incomplete MP endpoints for destination {dst[0]!r}."
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error} The destination will re-prefill.")
            return False

        for label, tier in (("src", src[1]), ("dst", dst[1])):
            if tier and tier != "LocalCPUBackend":
                psrl_logger.warning(f"[LMCache] MP transfer ignores {label} tier {tier!r}.")

        body = {
            "model_name": self.model_name,
            "world_size": self.kv_world_size,
            "token_ids": tokens,
            "cache_salt": "",
            "source_tier": "l2",
            "target_tier": "l1",
            "request_configs": (
                {"lmcache.tag.model_version": str(dst_model_version)} if dst_model_version >= 0 else None
            ),
        }

        # LMCache frees a warm job on its terminal poll. Keep polling accepted jobs after a sibling fails or SMG exits.
        tasks = [asyncio.create_task(self._submit_prefetch(url, body)) for url in dst_urls]
        for task in tasks:
            self._prefetches.add(task)
            task.add_done_callback(self._prefetch_done)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            chunks = {task.result() for task in done}
            if len(chunks) != 1:
                raise ValueError("Destination MP servers accepted different prefix lengths.")
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            self.last_transfer_error = f"Destination prefetch failed with error {e!r}."
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error} The destination will re-prefill.")
            return False
        # Seeds can warm a cache but only the coordinator can confirm ownership before a move.
        if not copy and confirmed and source and target and await self.refresh_peer_registry(max_age_s=0):
            if target != self._replica_members(dst[0]):
                self.last_transfer_error = f"Destination {dst[0]!r} changed during prefetch."
                return False
            if (
                source == self._replica_members(src[0])
                and all(peer.url not in dst_urls for peer in source.values())
                and len(tokens) // self.config.chunk_size in chunks
            ):
                await self._delete_at_source(src[0], body)
        return True

    def _prefetch_done(self, task: asyncio.Task[int]) -> None:
        """Collect late exceptions even when the transfer caller has already returned."""
        self._prefetches.discard(task)
        if not task.cancelled():
            task.exception()

    async def _submit_prefetch(self, base_url: str, body: dict) -> int:
        """Consume one warm prefetch's terminal status and return its completed chunk count."""
        url = f"{base_url}/cache/prefetches"
        submitted = await self._request_url("POST", url, body)
        request_id = submitted.get("request_id") if isinstance(submitted, dict) else None
        if not isinstance(request_id, str) or not request_id or submitted.get("status", "submitted") != "submitted":
            raise ValueError(f"MP server {base_url!r} accepted no work.")
        chunks = submitted.get("chunks")
        if type(chunks) is not int or chunks <= 0:
            raise ValueError(f"MP server {base_url!r} returned an invalid chunk count {chunks!r}.")
        await self._await_prefetch(f"{url}/{request_id}", chunks * body["world_size"])
        return chunks

    async def _await_prefetch(self, url: str, expected_keys: int) -> None:
        """Require all rank keys for each submitted chunk before allowing source deletion."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _PREFETCH_TIMEOUT_S
        while loop.time() < deadline:
            status = await self._request_url("GET", url)
            if not isinstance(status, dict):
                raise ValueError(f"Invalid prefetch response at {url!r}.")
            if "request_id" in status and status["request_id"] != url.rsplit("/", 1)[-1]:
                raise ValueError(f"Mismatched prefetch response at {url!r}.")
            state = status.get("status")
            if state == "completed":
                found = status.get("found_keys")
                total = status.get("total_keys")
                if type(found) is int and type(total) is int and found == expected_keys == total:
                    return
                raise ValueError(f"Acquired {found!r}/{total!r} keys at {url!r}, expected {expected_keys}.")
            if state not in ("pending", "submitted"):
                raise ValueError(f"Unexpected prefetch status {state!r} at {url!r}.")
            await asyncio.sleep(_PREFETCH_POLL_INTERVAL_S)
        raise asyncio.TimeoutError(f"Prefetch timed out after {_PREFETCH_TIMEOUT_S:.0f}s at {url!r}.")

    async def _delete_at_source(self, src_instance_id: str, body: dict) -> None:
        """
        Ask the coordinator to delete each source shard, respecting pins and locks.
        """
        if not src_instance_id or not self.config.coordinator_host:
            return
        for node_id in self._replica_members(src_instance_id):
            request = {
                "instance_id": node_id,
                "model_name": body["model_name"],
                "world_size": body["world_size"],
                "token_ids": body["token_ids"],
                "cache_salt": body["cache_salt"],
                "request_configs": body["request_configs"],
                "tier": "l1",
                "force": False,
            }
            try:
                result = await self._request_url("POST", f"{self.coordinator_url}/cache/delete", request)
                skipped = result.get("skipped") if isinstance(result, dict) else None
                if type(skipped) is not int or skipped < 0:
                    raise ValueError("Invalid source deletion response.")
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                psrl_logger.warning(f"[LMCache] Source delete on {node_id!r} failed with error {e!r}.")
                continue
            if skipped:
                psrl_logger.info(f"[LMCache] Source {node_id!r} retained {skipped} locked or pinned keys.")
