import copy
import logging
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from nixl._api import nixl_agent, nixl_agent_config
from omegaconf import DictConfig

from psrl.utils.common.worker_naming import gen_client_instance, gen_client_rank
from psrl.utils.nixl.block_fp8 import SCALE_SUFFIX
from psrl.utils.nixl.comm_plan import CommunicationPlanner, NIXLCommPlan
from psrl.utils.nixl.nixl_spec import NIXLClientInfo, NIXLClientType, NIXLSharding
from psrl.utils.nixl.notifications import NotifKind, decode

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))


class NIXLMetaServer:
    def __init__(self, server_name: str, nixl_config: DictConfig, broadcast_init_enabled: bool = False):
        self.server_name = server_name
        self.server_ip = nixl_config.server_ip
        self.server_port = nixl_config.server_port
        self.metadata_broadcast_max_workers = int(nixl_config.get("metadata_broadcast_max_workers", 8))
        if self.metadata_broadcast_max_workers < 1:
            raise ValueError("nixl.metadata_broadcast_max_workers must be at least 1.")
        self._peer_diffusion = bool(nixl_config.get("peer_diffusion", True))
        self._handshake_timeout = float(nixl_config.get("handshake_timeout_s", 1800.0))
        psrl_logger.info(
            f"[nixl-handshake] Initializing server agent={self.server_name!r} "
            f"UCX_TLS={os.environ.get('UCX_TLS')!r} "
            f"UCX_NET_DEVICES={os.environ.get('UCX_NET_DEVICES')!r}."
        )
        self.agent = nixl_agent(
            self.server_name,
            nixl_agent_config(
                enable_prog_thread=True,
                enable_listen_thread=True,
                listen_port=self.server_port,
                num_workers=self.metadata_broadcast_max_workers,
            ),
        )
        self.connected_clients: dict[str, list[str]] = {}
        self.client_sharding_dicts: dict[str, dict[str, NIXLSharding]] = {}
        self.client_infos: dict[str, NIXLClientInfo] = {}
        self.client_info_bytes: dict[str, bytes] = {}
        self.client_unified_sharding_dicts: dict[str, dict[str, NIXLSharding]] = {}
        self.comm_plan: NIXLCommPlan | None = None
        self._client_temp_mappings: dict[str, dict] = {}
        self._agents_reported: dict[NotifKind, set[str]] = {kind: set() for kind in NotifKind}
        self._broadcast_init_enabled = broadcast_init_enabled

    def _add_client(self, agent_name: str, client_name: str) -> None:
        clients = self.connected_clients.setdefault(agent_name, [])
        if client_name not in clients:
            clients.append(client_name)

    def _route_notif(self, agent_name: str, notif) -> None:
        """File one decoded handshake notification into its registry."""
        for client_name, payload in notif.entries.items():
            if notif.kind is NotifKind.SHARDING:
                self.client_sharding_dicts[client_name] = payload
            elif notif.kind is NotifKind.CLIENT_INFO:
                self.client_info_bytes[client_name] = payload
                self.client_infos[client_name] = NIXLClientInfo.deserialize(payload)
            elif notif.kind is NotifKind.TEMP_MAPPING:
                self._client_temp_mappings[client_name] = payload
            else:
                continue
            self._add_client(agent_name, client_name)
        self._agents_reported[notif.kind].add(agent_name)

    def drain_pull_acks(self, on_ack) -> None:
        """Deliver write-gate acknowledgements to `on_ack(instance, epoch)` while routing other mail."""
        for agent_name, notif_list in self.agent.get_new_notifs().items():
            for raw in notif_list:
                notif = decode(raw)
                if notif is None or notif.kind in (NotifKind.PULL_PREEMPT, NotifKind.CHUNK_DONE):
                    continue
                if notif.kind is NotifKind.PULL_PREEMPT_ACK:
                    for client_name, payload in notif.entries.items():
                        ack_epoch = int(payload.get("epoch", -1))
                        on_ack((gen_client_instance(client_name), gen_client_rank(client_name)), ack_epoch)
                    continue
                self._route_notif(agent_name, notif)

    def _wait_for(self, kind: NotifKind, expected_agents: int, timeout: float | None, what: str) -> None:
        """Block until `expected_agents` have reported `kind`."""
        budget = self._handshake_timeout if timeout is None else timeout
        start = time.monotonic()
        reported = self._agents_reported[kind]
        psrl_logger.info(f"Waiting for {expected_agents} agents to send {what}...")
        while len(reported) < expected_agents:
            for agent_name, notif_list in self.agent.get_new_notifs().items():
                for raw in notif_list:
                    notif = decode(raw)
                    if notif is not None and notif.kind in (
                        NotifKind.SHARDING,
                        NotifKind.CLIENT_INFO,
                        NotifKind.TEMP_MAPPING,
                    ):
                        self._route_notif(agent_name, notif)
            if len(reported) >= expected_agents:
                break
            elapsed = time.monotonic() - start
            if elapsed > budget:
                raise TimeoutError(
                    f"Timeout waiting for {expected_agents} agents to send {what}, "
                    f"{len(reported)} reported in {elapsed:.1f}s."
                )
            time.sleep(0.01)
        psrl_logger.info(f"{len(reported)} agents sent {what} after {time.monotonic() - start:.1f} seconds.")

    def wait_for_client_shardings(self, expected_agents: int = 1, timeout: float | None = None):
        self._wait_for(NotifKind.SHARDING, expected_agents, timeout, "sharding")

    def wait_for_client_infos(self, expected_agents: int = 1, timeout: float | None = None):
        self._wait_for(NotifKind.CLIENT_INFO, expected_agents, timeout, "client infos")

    def wait_for_client_temp_mappings(self, expected_agents: int = 1, timeout: float | None = None):
        self._wait_for(NotifKind.TEMP_MAPPING, expected_agents, timeout, "temp mappings")

    def make_unified_sharding(self):
        """Build unified finest-mesh shardings across all connected clients."""
        assert self._agents_reported[NotifKind.SHARDING], "No client has sent sharding yet."
        assert not self.client_unified_sharding_dicts, "Unified sharding already made."
        started = time.monotonic()
        all_keys: set[str] = set()
        for sharding_dict in self.client_sharding_dicts.values():
            all_keys.update(sharding_dict.keys())
        # A block scale shards like its weight, so a client holding only the weight produces
        # its scale on the scale tile declared by the rollouts.
        for key in [k for k in all_keys if k.endswith(SCALE_SUFFIX)]:
            base = key[: -len(SCALE_SUFFIX)]
            declared = {
                d[key].scale_tile
                for d in self.client_sharding_dicts.values()
                if key in d and getattr(d[key], "scale_tile", None) is not None
            }
            assert len(declared) <= 1, f"{key}: rollouts declare different scale tiles {sorted(declared)}."
            tile = next(iter(declared), None)
            for sharding_dict in self.client_sharding_dicts.values():
                held = sharding_dict.get(key)
                if (held is None or held.is_empty) and base in sharding_dict and not sharding_dict[base].is_empty:
                    sharding_dict[key] = copy.deepcopy(sharding_dict[base])
                    sharding_dict[key].scale_tile = tile
        finest_meshes: dict[str, dict[int, int]] = {}
        for key in all_keys:
            shard_mesh_list = []
            for sharding_dict in self.client_sharding_dicts.values():
                if key not in sharding_dict:
                    sharding_dict[key] = NIXLSharding.empty()
                shard_mesh_list.append(sharding_dict[key].shard_mesh)
            finest_shard_mesh = NIXLSharding.find_finest_shard_mesh(shard_mesh_list)
            finest_meshes[key] = dict(finest_shard_mesh)
            for client_name, sharding_dict in self.client_sharding_dicts.items():
                # Split parameters may share their input descriptor, so each key needs its own refinement.
                sharding = copy.deepcopy(sharding_dict[key])
                sharding.refactor_based_on_finer_shard_mesh(finest_shard_mesh)
                self.client_unified_sharding_dicts.setdefault(client_name, {})[key] = sharding
        psrl_logger.info(
            f"[timing] make_unified_sharding done: total={time.monotonic() - started:.3f}s, "
            f"n_clients={len(self.client_sharding_dicts)}, n_keys={len(finest_meshes)}."
        )
        if finest_meshes:
            worst = sorted(finest_meshes.items(), key=lambda kv: -math.prod(kv[1].values()))[:5]
            total_shards = sum(math.prod(m.values()) for m in finest_meshes.values())
            psrl_logger.info(
                "[finest mesh] n_keys=%d total_shards=%d, largest: %s.",
                len(finest_meshes),
                total_shards,
                ", ".join(f"{k}={dict(m)} ({math.prod(m.values())} shards)" for k, m in worst),
            )

    def make_comm_plan(self):
        """Build the communication plan across all registered clients."""
        assert self._agents_reported[NotifKind.CLIENT_INFO], "No client has sent client infos yet."
        assert not self.comm_plan, "Communication plan already made."
        started = time.monotonic()
        planner = CommunicationPlanner(peer_diffusion=self._peer_diffusion)
        self.comm_plan = planner.make_comm_plan(self.client_infos)
        psrl_logger.info(f"Communication plan made after {time.monotonic() - started:.3f} seconds.")

    def notify_all_client_shardings(self):
        """Notify all connected agents with their unified sharding dicts."""
        assert self._agents_reported[NotifKind.SHARDING], "No client has sent sharding yet."
        assert self.client_unified_sharding_dicts, "Unified sharding not made yet."
        for agent_name, client_names in self.connected_clients.items():
            client_sharding_dicts = {}
            for client_name in client_names:
                assert client_name in self.client_unified_sharding_dicts, (
                    f"Client {client_name} not found in unified sharding dicts."
                )
                client_sharding_dicts[client_name] = self.client_unified_sharding_dicts[client_name]
            self.agent.send_notif(agent_name, pickle.dumps(client_sharding_dicts))

    def _get_relevant_client_names_for_agent(self, agent_name: str) -> set[str]:
        """Return the client names whose descriptors `agent_name` actually needs."""
        my_clients: set[str] = set(self.connected_clients[agent_name])
        relevant: set[str] = set(my_clients)
        my_types: set[NIXLClientType] = {self.client_infos[c].type for c in my_clients if c in self.client_infos}

        type_needs: dict[NIXLClientType, NIXLClientType] = {
            NIXLClientType.PUSH_SIDE: NIXLClientType.PS_FOR_PUSH,
            NIXLClientType.PULL_SIDE: NIXLClientType.PS_FOR_PULL,
        }
        if not any(info.type is NIXLClientType.PS_FOR_PULL for info in self.client_infos.values()):
            type_needs[NIXLClientType.PULL_SIDE] = NIXLClientType.PUSH_SIDE

        needed_types = {dst for src, dst in type_needs.items() if src in my_types}
        for client_name, client_info in self.client_infos.items():
            if client_info.type in needed_types:
                relevant.add(client_name)

        if self.comm_plan is not None:
            for client_name in my_clients:
                relevant.update(self.comm_plan.peer_group_members(client_name))

        if self._broadcast_init_enabled:
            ps_types = {NIXLClientType.PS_FOR_PUSH, NIXLClientType.PS_FOR_PULL}
            if my_types & ps_types:
                for client_name, client_info in self.client_infos.items():
                    if client_info.type in ps_types:
                        relevant.add(client_name)
        return relevant

    def notify_all_client_infos_and_comm_plan(self):
        """Send each connected agent only its relevant client infos and scoped comm plan."""
        assert self._agents_reported[NotifKind.CLIENT_INFO], "No client has sent client infos yet."
        assert self.comm_plan, "Communication plan not made yet."
        all_serialized = {
            name: self.client_info_bytes.get(name) or info.serialize() for name, info in self.client_infos.items()
        }
        agent_names = list(self.connected_clients)
        if not agent_names:
            return
        max_workers = min(self.metadata_broadcast_max_workers, len(agent_names))

        def send_to_agent(agent_name: str) -> int:
            relevant = self._get_relevant_client_names_for_agent(agent_name)
            missing = relevant.difference(all_serialized)
            if missing:
                raise RuntimeError(f"Communication plan references missing client infos: {sorted(missing)}.")
            agent_plan = self.comm_plan.for_clients(self.connected_clients[agent_name])
            payload = pickle.dumps(
                {
                    "client_infos": {n: all_serialized[n] for n in relevant},
                    "comm_plan": agent_plan.serialize(),
                }
            )
            self.agent.send_notif(agent_name, payload)
            return len(payload)

        start = time.monotonic()
        total_bytes = 0
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nixl-meta-notify") as executor:
            futures = {executor.submit(send_to_agent, agent_name): agent_name for agent_name in agent_names}
            for future in as_completed(futures):
                try:
                    total_bytes += future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    psrl_logger.exception("Failed to notify NIXL agent %s.", futures[future])
                    raise
        psrl_logger.info(
            "[timing] notify client infos done: agents=%d total_bytes=%d elapsed=%.3fs.",
            len(agent_names),
            total_bytes,
            time.monotonic() - start,
        )

    def notify_all_client_temp_mappings(self):
        """Send each connected agent only its local clients' temp mappings."""
        assert self._agents_reported[NotifKind.TEMP_MAPPING], "No client has sent temp mappings yet."
        agent_names = list(self.connected_clients)
        if not agent_names:
            return
        max_workers = min(self.metadata_broadcast_max_workers, len(agent_names))

        def send_to_agent(agent_name: str) -> int:
            payload = pickle.dumps({c: self._client_temp_mappings[c] for c in self.connected_clients[agent_name]})
            self.agent.send_notif(agent_name, payload)
            return len(payload)

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="nixl-meta-temp-notify") as executor:
            futures = {executor.submit(send_to_agent, agent_name): agent_name for agent_name in agent_names}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    psrl_logger.exception("Failed to notify NIXL temp mappings to agent %s.", futures[future])
                    raise

    def shutdown(self):
        """Shutdown the meta server."""
        for agent_name in self.connected_clients:
            self.agent.remove_remote_agent(agent_name)
        self.agent.invalidate_local_metadata(self.server_ip, self.server_port)
