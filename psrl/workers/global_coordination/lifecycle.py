"""
Control gateway eligibility and GPU memory for every inference role.
"""

from __future__ import annotations

import asyncio
import json

import aiohttp

from psrl.workers.elastic.cluster_topology import InstanceStatus
from psrl.workers.gen.smg_adapter import (
    WORKERS_PAUSE_PATH,
    WORKERS_RESUME_PATH,
    WORKERS_UPDATE_WEIGHT_VERSION_PATH,
    build_pause_resume_payload,
    build_weight_version_updates,
)
from psrl.workers.gen.utils import DEFAULT_MAX_CONNECTIONS, DEFAULT_TIMEOUT

from .model_state import ModelState


class GatewayClient:
    def __init__(self) -> None:
        connector = aiohttp.TCPConnector(limit=DEFAULT_MAX_CONNECTIONS, ttl_dns_cache=300)
        self.session = aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT))

    async def request(self, method: str, url: str, **kwargs):
        async with self.session.request(method, url, **kwargs) as response:
            response.raise_for_status()
            content = await response.text()
            return json.loads(content) if content.strip() else {}

    async def get(self, model: ModelState, path: str, params=None):
        return await self.request("GET", f"{model.gateway_url}{path}", params=params)

    async def post(self, model: ModelState, path: str, payload, params=None):
        return await self.request("POST", f"{model.gateway_url}{path}", json=payload, params=params)

    async def routing(self, model: ModelState, running: bool) -> None:
        path = "/routing_loop/resume" if running else "/routing_loop/pause"
        data = await self.post(model, path, {}, params={"wait": "true"} if not running else {})
        if "paused" in data and bool(data["paused"]) == running:
            raise RuntimeError(f"Unexpected gateway routing state: {data!r}.")
        if not running and (data.get("selecting") or data.get("active_dispatch_handoffs", 0)):
            raise RuntimeError(f"Gateway dispatch did not drain: {data!r}.")

    async def eligibility(self, model: ModelState, replica_ids: list[str], active: bool) -> None:
        if not replica_ids:
            return
        result = await self.post(
            model, WORKERS_RESUME_PATH if active else WORKERS_PAUSE_PATH, build_pause_resume_payload(replica_ids)
        )
        expected = sum(model.replicas[rid].dp_size for rid in set(replica_ids))
        if result.get("rejected", 0) or int(result.get("updated", 0)) != expected:
            raise RuntimeError(f"Incomplete gateway eligibility update: expected={expected}, result={result!r}.")

    async def pause_replicas(self, model: ModelState, replica_ids: list[str]) -> None:
        if not replica_ids:
            return
        async with model.routing_lock:
            try:
                await self.routing(model, False)
                await self.eligibility(model, replica_ids, False)
            finally:
                await self.routing(model, True)

    async def publish_versions(self, model: ModelState, updates: list[dict]) -> None:
        if not updates:
            return
        result = await self.post(model, WORKERS_UPDATE_WEIGHT_VERSION_PATH, updates)
        if result.get("rejected", 0) or int(result.get("updated", 0)) != len(updates):
            raise RuntimeError(f"Gateway rejected weight versions: {result!r}.")


class ReplicaLifecycle:
    def __init__(self, gateway: GatewayClient, use_nixl: bool = True) -> None:
        self.gateway = gateway
        self.use_nixl = use_nixl

    async def awake(self, model: ModelState, instance_ids: list) -> list:
        instance_ids = model.expand_instances(instance_ids)
        replica_ids = sorted(
            {iid[0] for iid in instance_ids if model.replicas[iid[0]].status is InstanceStatus.AWAKEN}
        )
        sleeping = await asyncio.gather(*(model.replicas[rid].server.is_sleeping.remote() for rid in replica_ids))
        awake = {rid for rid, asleep in zip(replica_ids, sleeping, strict=True) if not asleep}
        return [iid for iid in instance_ids if iid[0] in awake]

    async def pull_and_publish(self, model: ModelState, rid: str, required_version: int) -> None:
        """Publish the version actually loaded by the replica to every data parallel rank."""
        version = await model.replicas[rid].server.pull_model_for_sync.remote(required_version)
        await self._publish_loaded_versions(model, {rid: version})

    async def _publish_loaded_versions(self, model: ModelState, versions: dict[str, int]) -> None:
        """Publish all loaded replicas together and commit only after gateway acknowledgement."""
        loaded = {iid: versions[iid[0]] for iid in model.versions if iid[0] in versions}
        updates = []
        for iid, version in loaded.items():
            updates.extend(build_weight_version_updates([iid], version))
        await self.gateway.publish_versions(model, updates)
        for iid, version in loaded.items():
            model.set_version(iid, version)
            model.target_versions[iid] = version

    async def sync_replica(self, model: ModelState, rid: str, required_version: int) -> None:
        """Keep admission closed until the gateway has accepted the loaded version."""
        replica = model.replicas[rid]
        try:
            await replica.server.pause_for_sync.remote()
            await self.pull_and_publish(model, rid, required_version)
            await replica.server.resume_after_sync.remote()
            replica.needs_sync_recovery = False
        except BaseException:
            await self.quarantine(model, [rid])
            raise

    async def quarantine(self, model: ModelState, replica_ids: list[str]) -> None:
        """
        Exclude failed replicas from synchronization and routing until recovery.
        """
        for rid in replica_ids:
            model.replicas[rid].status = InstanceStatus.UNKNOWN
            model.replicas[rid].needs_sync_recovery = True

        async def fail_sync(rid: str) -> None:
            await model.replicas[rid].server.fail_sync.remote()

        await asyncio.gather(*(fail_sync(rid) for rid in replica_ids), return_exceptions=True)
        await self.gateway.eligibility(model, replica_ids, False)

    async def sleep(self, model: ModelState, instance_ids: list) -> bool:
        replica_ids = sorted({iid[0] for iid in model.expand_instances(instance_ids)})
        async with await model.reserve(replica_ids):
            sleeping = await asyncio.gather(*(model.replicas[rid].server.is_sleeping.remote() for rid in replica_ids))
            release_ids = []
            for rid, asleep in zip(replica_ids, sleeping, strict=True):
                replica = model.replicas[rid]
                if replica.status is InstanceStatus.UNKNOWN or not asleep:
                    release_ids.append(rid)
                else:
                    replica.status = InstanceStatus.ASLEEP
            await self.gateway.pause_replicas(model, replica_ids)

            async def release(rid):
                replica = model.replicas[rid]
                force = replica.status is InstanceStatus.UNKNOWN
                replica.status = InstanceStatus.UNKNOWN
                method = replica.server.nixl_sleep if model.dynamic_weights and self.use_nixl else replica.server.sleep
                kwargs = {"level": 2, **({"force": True} if force else {})}
                await method.remote(**kwargs)
                replica.status = InstanceStatus.ASLEEP

            results = await asyncio.gather(*(release(rid) for rid in release_ids), return_exceptions=True)
            self._raise_failures("Sleep", results)
        return True

    async def wake(self, model: ModelState, instance_ids: list) -> bool:
        replica_ids = sorted({iid[0] for iid in model.expand_instances(instance_ids)})
        async with await model.reserve(replica_ids):
            sleeping = await asyncio.gather(*(model.replicas[rid].server.is_sleeping.remote() for rid in replica_ids))
            wake_ids = [
                rid
                for rid, asleep in zip(replica_ids, sleeping, strict=True)
                if asleep or model.replicas[rid].status is not InstanceStatus.AWAKEN
            ]
            recovery_ids = {rid for rid in wake_ids if model.replicas[rid].status is InstanceStatus.UNKNOWN}
            await self.gateway.pause_replicas(model, wake_ids)
            for rid in wake_ids:
                model.replicas[rid].status = InstanceStatus.UNKNOWN

            async def restore(rid):
                replica = model.replicas[rid]
                if rid in recovery_ids:
                    release = (
                        replica.server.nixl_sleep if model.dynamic_weights and self.use_nixl else replica.server.sleep
                    )
                    await release.remote(level=2, force=True)
                if model.dynamic_weights:
                    method = replica.server.nixl_wake_up if self.use_nixl else replica.server.wake_up
                    await method.remote()
                    if replica.needs_sync_recovery:
                        await self.sync_replica(model, rid, model.ps_version)
                    else:
                        await self.pull_and_publish(model, rid, model.ps_version)
                else:
                    await replica.server.wake_up.remote()

            results = await asyncio.gather(*(restore(rid) for rid in wake_ids), return_exceptions=True)
            failed = {rid for rid, result in zip(wake_ids, results, strict=True) if isinstance(result, BaseException)}
            ready = [rid for rid in replica_ids if rid not in failed]
            await self.gateway.eligibility(model, ready, True)
            for rid in ready:
                model.replicas[rid].status = InstanceStatus.AWAKEN
            self._raise_failures("Wake", results)
        return True

    @staticmethod
    def _raise_failures(operation: str, results: list) -> None:
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise RuntimeError(f"{operation} failed for inference replicas: {failures!r}.") from failures[0]

    async def initialize_nixl(self, model: ModelState) -> None:
        self.require_dynamic(model)
        await asyncio.gather(*(replica.server.init_nixl_client.remote() for replica in model.replicas.values()))
        model.nixl_ready.set()

    async def nixl_protocol(self, model: ModelState, full_tag: str = "all") -> None:
        self.require_dynamic(model)
        if full_tag not in {"all", "rollout", "validate", "meta"}:
            raise ValueError(f"Unknown NIXL protocol tag: {full_tag!r}.")
        await model.nixl_ready.wait()
        await asyncio.gather(
            *(
                replica.server.nixl_protocol.remote("full" if full_tag in {"all", replica.tag} else "meta")
                for replica in model.replicas.values()
            )
        )

    async def convert_nixl(self, model: ModelState) -> None:
        self.require_dynamic(model)
        await model.nixl_ready.wait()
        await asyncio.gather(*(replica.server.nixl_convert_params.remote() for replica in model.replicas.values()))

    async def initial_pull(self, model: ModelState, tag: str = "rollout") -> None:
        self.require_dynamic(model)
        replicas = model.replica_ids(tag)
        version = model.ps_version

        async def load(rid: str) -> int:
            server = model.replicas[rid].server
            if version:
                return await server.pull_model_for_sync.remote(version)
            # Version zero still needs a real load because the engine starts with dummy weights.
            await server.pull_model.remote()
            return 0

        loaded = await asyncio.gather(*(load(rid) for rid in replicas))
        await self._publish_loaded_versions(model, dict(zip(replicas, loaded, strict=True)))

    @staticmethod
    def require_dynamic(model: ModelState) -> None:
        if not model.dynamic_weights:
            raise ValueError(f"Static model has no parameter server weight lifecycle: {model.scope!r}.")
