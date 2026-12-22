"""
Manage session admission and cache transfer resources for policy replicas.
"""

from __future__ import annotations

import asyncio
import os

from psrl.workers.elastic.cluster_topology import InstanceStatus
from psrl.workers.gen.session_scheduler import InstanceCapacity, SessionInfo, ThunderAgentScheduler

from .lifecycle import GatewayClient
from .model_state import ModelState


class PolicyAuxiliary:
    def __init__(self, config, gateway: GatewayClient, session_router_url: str | None) -> None:
        self.config = config
        self.gateway = gateway
        self.session_url = session_router_url.rstrip("/") if session_router_url else None
        self.controller = None
        self.controller_url = None
        self.kv_capacity = {}

    async def sessions(self, model: ModelState) -> None:
        cfg = self.config.psrl.rollout_coordination.session_strategy.thunder_agent
        scheduler = ThunderAgentScheduler(
            env_token_weight=float(cfg.get("env_token_weight", 1.0)),
            buffer_per_session=int(cfg.get("buffer_per_session", 100)),
            global_scope=cfg.get("continue_scope", "bucketed") == "global",
        )
        while await model.wait_interval(cfg.get("check_interval_in_ms", 1000) / 1000):
            for rid in model.replica_ids("rollout"):
                if rid not in self.kv_capacity:
                    self.kv_capacity[rid] = int(await model.replicas[rid].server.get_total_kv_cache_tokens.remote())
            capacities = [
                InstanceCapacity(
                    iid, self.kv_capacity[iid[0]], round(stats.get_kv_cache_utilization() * self.kv_capacity[iid[0]])
                )
                for iid, stats in model.engine_status.items()
                if iid[0] in self.kv_capacity and model.replicas[iid[0]].status is InstanceStatus.AWAKEN
            ]
            payload = await self.gateway.request("GET", f"{self.session_url}/control/sessions")
            sessions = []
            for item in payload.get("sessions", []):
                if item.get("closing"):
                    continue
                worker, rank = item.get("base_worker_id"), item.get("target_dp_rank")
                sessions.append(
                    SessionInfo(
                        str(item["session_id"]),
                        (str(worker), int(rank)) if worker is not None and rank is not None else None,
                        str(item.get("status", "env")),
                        str(item.get("hang_state", "running")),
                        int(item.get("total_tokens", 0)),
                    )
                )
            hang, resume = scheduler.decide(capacities, sessions)
            if hang:
                await self.gateway.request(
                    "POST", f"{self.session_url}/control/hang", json=[{"session_id": sid} for sid in hang]
                )
            if resume:
                updates = [
                    {
                        "session_id": sid,
                        **(
                            {"base_worker_id": str(iid[0]), "target_dp_rank": str(iid[1])}
                            if cfg.get("continue_force_pin", False)
                            else {}
                        ),
                    }
                    for sid, iid in resume
                ]
                await self.gateway.request("POST", f"{self.session_url}/control/continue", json=updates)

    def _build_lmcache_coordinator_config(self):
        from omegaconf import OmegaConf

        from psrl.utils.kv_cache.config import LMCacheConfig

        raw = OmegaConf.to_container(self.config.psrl.get("lmcache", OmegaConf.create()), resolve=True) or {}
        raw["coordinator_host"] = str(self.config.psrl.get("ps_manager_ip", "127.0.0.1"))
        return LMCacheConfig(**raw)

    async def start_cache_coordinator(self, model: ModelState) -> str:
        """Start the shared LMCache MP coordinator subprocess before engine init."""
        from psrl.utils.kv_cache.runtime import start_coordinator

        if self.controller is not None:
            if self.controller.poll() is None:
                return self.controller_url
            raise RuntimeError("LMCache MP coordinator has exited.")
        lmcache_cfg = self._build_lmcache_coordinator_config()
        log_dir = os.path.expanduser(self.config.psrl.logging_path)
        log_path = os.path.join(log_dir, "lmcache_coordinator.log")
        self.controller = await start_coordinator(lmcache_cfg, log_path)
        self.controller_url = f"http://{lmcache_cfg.coordinator_host}:{lmcache_cfg.coordinator_port}"
        return self.controller_url

    async def initialize_cache_peers(self, model: ModelState) -> None:
        """Verify that node-local LMCache MP servers registered with the coordinator."""
        if not self.controller_url:
            raise RuntimeError("Start the LMCache MP coordinator before verifying peers.")
        payload = await self.gateway.request("GET", f"{self.controller_url}/instances")
        instances = payload.get("instances", []) if isinstance(payload, dict) else (payload or [])
        registered = {inst.get("instance_id") for inst in instances if isinstance(inst, dict)}
        if not registered:
            raise RuntimeError(
                "LMCache MP coordinator reports no registered instances. "
                "Verify that node-local MP servers started cleanly."
            )

    async def close(self) -> None:
        if self.controller is not None:
            from psrl.utils.kv_cache.process import stop_process

            await asyncio.to_thread(stop_process, self.controller, "LMCache coordinator")
            self.controller = None
