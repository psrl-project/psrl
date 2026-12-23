import copy
import logging
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from nixl._api import nixl_agent, nixl_agent_config
from omegaconf import DictConfig

from psrl.utils.common.worker_naming import gen_client_instance, gen_client_rank, model_role_of
from psrl.utils.nixl.comm_plan import CommunicationPlanner, NIXLCommPlan, merge_comm_plans
from psrl.utils.nixl.membership import (
    JoinDecision,
    JoinVerdict,
    Membership,
    MembershipChange,
    MembershipEvent,
    classify_join,
)
from psrl.utils.nixl.nixl_spec import NIXLClientInfo, NIXLClientType, NIXLSharding
from psrl.utils.nixl.notifications import NotifKind, RevokeOutcome, decode, encode, encode_member_leave
from psrl.utils.nixl.registration_policy import descriptor_readers_by_source

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))

LEAVE_RESEND_INTERVAL_S = 1.0


class NIXLMetaServer:
    def __init__(self, server_name: str, nixl_config: DictConfig, broadcast_init_enabled: bool = False):
        self.server_name = server_name
        self.server_ip = nixl_config.server_ip
        self.server_port = nixl_config.server_port
        self.metadata_broadcast_max_workers = int(nixl_config.get("metadata_broadcast_max_workers", 8))
        if self.metadata_broadcast_max_workers < 1:
            raise ValueError("nixl.metadata_broadcast_max_workers must be at least 1")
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
        self.finest_shard_meshes: dict[str, dict[int, int]] = {}
        self.comm_plan: NIXLCommPlan | None = None
        self._descriptor_readers: dict[str, dict[str, set[str]]] = {}
        self._client_temp_mappings: dict[str, dict] = {}
        self._agents_reported: dict[NotifKind, set[str]] = {kind: set() for kind in NotifKind}
        self._membership = Membership(admit=self._classify_joiner)
        self._broadcast_init_enabled = broadcast_init_enabled

    def _add_client(self, agent_name: str, client_name: str) -> None:
        clients = self.connected_clients.setdefault(agent_name, [])
        if client_name not in clients:
            clients.append(client_name)

    def _remote_metadata_ready(self, agent_name: str) -> bool:
        """Return whether this server can address ``agent_name`` as a remote NIXL peer."""
        try:
            return bool(self.agent.check_remote_metadata(agent_name))
        except Exception as exc:
            psrl_logger.warning(f"[nixl-handshake] check_remote_metadata({agent_name}) raised {exc!r}.")
            return False

    def _log_remote_metadata_probe(self, stage: str) -> tuple[list[str], list[str]]:
        """Probe remote metadata for every connected agent and log ready vs missing."""
        ready = [a for a in self.connected_clients if self._remote_metadata_ready(a)]
        missing = [a for a in self.connected_clients if a not in ready]
        psrl_logger.info(
            f"[nixl-handshake] {stage}: remote_md_ready={ready} remote_md_missing={missing} "
            f"connected_clients={dict(self.connected_clients)}."
        )
        return ready, missing

    def _assert_reported(self, kind: NotifKind, what: str) -> None:
        assert self._agents_reported[kind], f"No client has sent {what} yet."

    def _drain_notifs(self) -> None:
        """Consume pending notifications once and route each tagged message to its registry."""
        for agent_name, notif_list in self.agent.get_new_notifs().items():
            for raw in notif_list:
                notif = decode(raw)
                if notif is None or notif.kind in (
                    NotifKind.PULL_PREEMPT,
                    NotifKind.PULL_PREEMPT_ACK,
                    NotifKind.CHUNK_DONE,
                ):
                    continue
                self._route_notif(agent_name, notif)

    def _route_notif(self, agent_name: str, notif) -> None:
        """File one decoded notification into its registry."""
        for client_name, payload in notif.entries.items():
            if notif.kind is NotifKind.LEAVE_ACK:
                self._membership.record_revocation(client_name, agent_name)
                continue
            if notif.kind is NotifKind.MEMBER_LEAVE:
                psrl_logger.warning(f"Server received MEMBER_LEAVE for {client_name} from {agent_name}")
                continue
            if notif.kind is NotifKind.SHARDING:
                self.client_sharding_dicts[client_name] = payload
            elif notif.kind is NotifKind.CLIENT_INFO:
                self.client_info_bytes[client_name] = payload
                self.client_infos[client_name] = NIXLClientInfo.deserialize(payload)
            elif notif.kind is NotifKind.TEMP_MAPPING:
                self._client_temp_mappings[client_name] = payload
            elif notif.kind is NotifKind.UPDATE_INFO:
                self.client_info_bytes[client_name] = payload["info"]
                self.client_infos[client_name] = NIXLClientInfo.deserialize(payload["info"])
                self._client_temp_mappings[client_name] = payload["temp_mapping"]
            self._add_client(agent_name, client_name)
        self._agents_reported[notif.kind].add(agent_name)

    def drain_pull_acks(self, epoch: int, on_ack) -> None:
        """Deliver write-gate acknowledgements to ``on_ack(instance, epoch)`` while routing other mail."""
        del epoch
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
        """Block until ``expected_agents`` have reported ``kind``."""
        budget = self._handshake_timeout if timeout is None else timeout
        start = time.monotonic()
        reported = self._agents_reported[kind]
        psrl_logger.info(f"Waiting for {expected_agents} agents to send {what}...")
        while len(reported) < expected_agents:
            self._drain_notifs()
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

    def registered_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Reconstruct global tensor shapes from registered member metadata."""
        shapes: dict[str, tuple[int, ...]] = {}
        for client_name, info in self.client_infos.items():
            sharding_dict = self.client_sharding_dicts.get(client_name) or {}
            for key, tensor_info in info.tensor_infos.items():
                if key in shapes:
                    continue
                meta = next((m for m in tensor_info.shard_meta_infos if m is not None), None)
                if meta is None:
                    continue
                mesh = dict(getattr(sharding_dict.get(key), "shard_mesh", {}) or {})
                shapes[key] = tuple(extent * mesh.get(dim, 1) for dim, extent in enumerate(meta.shape))
        return shapes

    def _classify_joiner(self, client: str) -> tuple[bool, bool, str]:
        decisions = self.classify_incoming_client(
            self.client_sharding_dicts.get(client, {}),
            tensor_shapes=self.registered_tensor_shapes(),
        )
        for key, decision in decisions.items():
            if decision.verdict is JoinVerdict.REJECT:
                return False, False, f"{key}: {decision.detail}"
        for key, decision in decisions.items():
            if decision.verdict is JoinVerdict.RESHARD:
                return True, True, f"{key}: {decision.detail}"
        return True, False, ""

    def admit_joiners(self, timeout: float | None = None) -> list[MembershipChange]:
        """Absorb late-joining clients, replan sharding/comm plan, and broadcast updates."""
        self._drain_notifs()
        joiners = sorted(set(self.client_sharding_dicts) - self._membership.members)
        if not joiners:
            return []

        changes = [self._membership.join(client) for client in joiners]
        admitted = [c for c in changes if c.event is MembershipEvent.JOINED]
        for refused in (c for c in changes if c.event is MembershipEvent.REFUSED):
            self.client_sharding_dicts.pop(refused.client, None)
            psrl_logger.warning(f"Refused join from {refused.client}: {refused.reason}")
        if not admitted:
            return changes

        admitted_names = {c.client for c in admitted}
        new_agents = {
            agent
            for agent, clients in self.connected_clients.items()
            if admitted_names.intersection(clients) and agent not in self._agents_reported[NotifKind.CLIENT_INFO]
        }
        psrl_logger.info(
            f"Admitting {len(admitted)} joiner(s): {sorted(admitted_names)}. "
            f"Replanning for {len(self._membership.members)} member(s)."
        )
        self.make_unified_sharding(rebuild=True)
        self.notify_all_client_shardings()
        if new_agents:
            self._wait_for(
                NotifKind.CLIENT_INFO,
                len(self._agents_reported[NotifKind.CLIENT_INFO]) + len(new_agents),
                timeout,
                "client infos from joiners",
            )
        self.make_comm_plan(rebuild=True)
        self.notify_all_client_infos_and_comm_plan()
        return changes

    def _holder_agents_of(self, client: str) -> set[str]:
        own_agent = getattr(self.client_infos.get(client), "agent_name", "")
        agents = {
            agent_name
            for agent_name, client_names in self.connected_clients.items()
            if any(name in self._membership.members and name != client for name in client_names)
        }
        return agents - {own_agent} if own_agent else agents

    def release_member(
        self,
        client: str,
        timeout: float | None = None,
        *,
        in_flight: int = 0,
    ) -> MembershipChange:
        """Drain, confirm descriptor revocation across holders, remove ``client``, and replan."""
        self._membership.begin_leave(client)
        if in_flight > 0:
            raise RuntimeError(f"{client} still has {in_flight} reader(s) in flight, drain before releasing.")
        leaver_agent = getattr(self.client_infos.get(client), "agent_name", "")
        required = self._holder_agents_of(client)
        budget = self._handshake_timeout if timeout is None else timeout
        payload = encode_member_leave(client, leaver_agent)

        start = time.monotonic()
        outstanding = required - self._membership.revoked_by(client)
        last_send = -LEAVE_RESEND_INTERVAL_S
        while outstanding:
            now = time.monotonic()
            if now - last_send >= LEAVE_RESEND_INTERVAL_S:
                last_send = now
                for agent_name in sorted(outstanding):
                    try:
                        self.agent.send_notif(agent_name, payload)
                    except Exception as exc:
                        psrl_logger.warning(f"Could not send MEMBER_LEAVE for {client} to {agent_name}: {exc}")
            self._drain_notifs()
            outstanding = required - self._membership.revoked_by(client)
            if not outstanding:
                break
            if time.monotonic() - start > budget:
                outcome = RevokeOutcome(
                    leaver=client,
                    required=frozenset(required),
                    acked=frozenset(self._membership.revoked_by(client)),
                )
                raise TimeoutError(outcome.describe())
            time.sleep(0.01)

        change = self._membership.complete_leave(client, in_flight=in_flight, required_revokers=required)
        psrl_logger.info(
            f"Released {client} after {len(required)} holder agent(s) confirmed revocation "
            f"in {time.monotonic() - start:.2f}s."
        )
        self._forget_client(client)
        if self._membership.members:
            self.make_unified_sharding(rebuild=True)
            self.notify_all_client_shardings()
            self.make_comm_plan(rebuild=True)
            self.notify_all_client_infos_and_comm_plan()
        return change

    def _forget_client(self, client: str) -> None:
        self.client_sharding_dicts.pop(client, None)
        self.client_unified_sharding_dicts.pop(client, None)
        self.client_infos.pop(client, None)
        self.client_info_bytes.pop(client, None)
        self._client_temp_mappings.pop(client, None)
        for agent_name, client_names in list(self.connected_clients.items()):
            if client in client_names:
                client_names.remove(client)
            if not client_names:
                del self.connected_clients[agent_name]
                for reported in self._agents_reported.values():
                    reported.discard(agent_name)

    def make_unified_sharding(self, *, rebuild: bool = False):
        """Build unified finest-mesh shardings separately per model role."""
        self._assert_reported(NotifKind.SHARDING, "sharding")
        assert rebuild or not self.client_unified_sharding_dicts, (
            "Unified sharding already made, pass rebuild=True to replan after a join."
        )
        started = time.monotonic()
        by_role: dict[str, dict] = {}
        for client_name, sharding_dict in self.client_sharding_dicts.items():
            by_role.setdefault(model_role_of(client_name), {})[client_name] = sharding_dict
        for role_dicts in (by_role[r] for r in sorted(by_role)):
            self._unify_role(role_dicts)
        psrl_logger.info(
            f"[timing] make_unified_sharding done: total={time.monotonic() - started:.3f}s, "
            f"roles={sorted(by_role)}, n_clients={len(self.client_sharding_dicts)}"
        )
        self.log_finest_mesh_summary()

    def _unify_role(self, client_sharding_dicts: dict) -> None:
        all_keys: set[str] = set()
        for sharding_dict in client_sharding_dicts.values():
            all_keys.update(sharding_dict.keys())
        for key in all_keys:
            shard_mesh_list = []
            for sharding_dict in client_sharding_dicts.values():
                if key not in sharding_dict:
                    sharding_dict[key] = NIXLSharding.empty()
                shard_mesh_list.append(sharding_dict[key].shard_mesh)
            finest_shard_mesh = NIXLSharding.find_finest_shard_mesh(shard_mesh_list)
            self.finest_shard_meshes[key] = dict(finest_shard_mesh)
            for client_name, sharding_dict in client_sharding_dicts.items():
                # Split parameters may share their input descriptor, so each key needs its own refinement.
                sharding = copy.deepcopy(sharding_dict[key])
                sharding.refactor_based_on_finer_shard_mesh(finest_shard_mesh)
                self.client_unified_sharding_dicts.setdefault(client_name, {})[key] = sharding

    def log_finest_mesh_summary(self, top_n: int = 5) -> None:
        """Log the largest finest meshes so unexpected LCM growth is visible at handshake."""
        if not self.finest_shard_meshes:
            return
        worst = sorted(self.finest_shard_meshes.items(), key=lambda kv: -math.prod(kv[1].values()))[:top_n]
        total_shards = sum(math.prod(m.values()) for m in self.finest_shard_meshes.values())
        psrl_logger.info(
            "[finest mesh] n_keys=%d total_shards=%d, largest: %s",
            len(self.finest_shard_meshes),
            total_shards,
            ", ".join(f"{k}={dict(m)} ({math.prod(m.values())} shards)" for k, m in worst),
        )

    def classify_incoming_client(
        self,
        new_sharding_dict: dict[str, NIXLSharding],
        tensor_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> dict[str, JoinDecision]:
        """Classify a joining client against the established finest meshes, returning non-FAST_PATH keys."""
        decisions: dict[str, JoinDecision] = {}
        for key, sharding in new_sharding_dict.items():
            established = self.finest_shard_meshes.get(key)
            if established is None:
                continue
            shapes = {key: tensor_shapes[key]} if tensor_shapes and key in tensor_shapes else {}
            decision = classify_join(established, sharding.shard_mesh, shapes)
            if decision.verdict is not JoinVerdict.FAST_PATH:
                decisions[key] = decision
        return decisions

    def make_comm_plan(self, *, rebuild: bool = False):
        """Build per-model communication plans and cache descriptor-reader inversion."""
        self._assert_reported(NotifKind.CLIENT_INFO, "client infos")
        assert rebuild or not self.comm_plan, "Communication plan already made, pass rebuild=True to replan."
        started = time.monotonic()
        planner = CommunicationPlanner(peer_diffusion=self._peer_diffusion)
        by_role: dict[str, dict] = {}
        for name, info in self.client_infos.items():
            by_role.setdefault(model_role_of(name), {})[name] = info
        plans = [planner.make_comm_plan(by_role[r]) for r in sorted(by_role)]
        self.comm_plan = plans[0] if len(plans) == 1 else merge_comm_plans(plans)
        self._descriptor_readers = descriptor_readers_by_source(self.comm_plan)
        psrl_logger.info(f"Communication plan made after {time.monotonic() - started:.3f} seconds.")

    def readers_of(self, client_names) -> set[str]:
        """Return clients whose cached infos must update when ``client_names`` re-register."""
        readers: set[str] = set()
        for name in client_names:
            for key_readers in self._descriptor_readers.get(name, {}).values():
                readers.update(reader for reader in key_readers if reader != name)
        return readers

    def notify_all_client_shardings(self):
        """Notify all connected agents with their unified sharding dicts."""
        self._assert_reported(NotifKind.SHARDING, "sharding")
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
        """Return the client names whose descriptors ``agent_name`` actually needs."""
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
        self._assert_reported(NotifKind.CLIENT_INFO, "client infos")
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
                raise RuntimeError(f"Communication plan references missing client infos: {sorted(missing)}")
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
                    psrl_logger.exception("Failed to notify NIXL agent %s", futures[future])
                    raise
        psrl_logger.info(
            "[timing] notify client infos done: agents=%d total_bytes=%d elapsed=%.3fs",
            len(agent_names),
            total_bytes,
            time.monotonic() - start,
        )

    def notify_all_client_temp_mappings(self):
        """Send each connected agent only its local clients' temp mappings."""
        self._assert_reported(NotifKind.TEMP_MAPPING, "temp mappings")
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
                    psrl_logger.exception("Failed to notify NIXL temp mappings to agent %s", futures[future])
                    raise

    def wait_for_update_infos(self, expected_agents: int, timeout: float | None = None):
        self._agents_reported[NotifKind.UPDATE_INFO].clear()
        self._wait_for(NotifKind.UPDATE_INFO, expected_agents, timeout, "updated client infos")

    def broadcast_update_client_infos(self, dst_agent_names: list[str], update_client_names: list[str]):
        """Broadcast updated client infos to the specified destination agents."""
        sources = sorted(set(update_client_names))
        plan = {
            "sources": {
                name: {
                    "info": self.client_info_bytes.get(name) or self.client_infos[name].serialize(),
                    "temp_mapping": self._client_temp_mappings[name],
                }
                for name in sources
            },
            "destinations": {agent: {"sources": sources, "conn_info": b""} for agent in dst_agent_names},
        }
        self._broadcast_grouped(plan)

    def broadcast_update_client_infos_to_readers(self, update_client_names: list[str]) -> list[str]:
        """Send each destination agent only the updated source infos its readers consume."""
        delivered, plan = self.plan_update_broadcast(update_client_names)
        if not plan:
            return delivered
        total_bytes, agents = self._broadcast_grouped(plan)
        psrl_logger.info(
            f"{self.server_name}: updated {len(update_client_names)} client(s) to "
            f"{len(delivered)} reader client(s) on {agents} agent(s), {total_bytes / 1e6:.2f} MB."
        )
        return delivered

    def plan_update_broadcast(self, update_client_names: list[str]) -> tuple[list[str], dict]:
        """Build a picklable per-destination update plan for parallel or server-side fan-out."""
        readers = self.readers_of(update_client_names)
        if not readers:
            return [], {}
        infos = self.client_infos
        siblings: dict[str, set[str]] = {}
        for name in infos:
            siblings.setdefault(self._instance_group(name), set()).add(name)

        source_readers = {
            source: {
                reader
                for key_readers in self._descriptor_readers.get(source, {}).values()
                for reader in key_readers
                if reader != source
            }
            for source in update_client_names
        }
        group_sources: dict[str, set[str]] = {}
        for reader in readers:
            group = self._instance_group(reader)
            needed = {source for source, rs in source_readers.items() if reader in rs}
            if needed:
                group_sources.setdefault(group, set()).update(needed)

        delivered: set[str] = set()
        updates_by_agent: dict[str, set[str]] = {}
        conn_info: dict[str, bytes] = {}
        for group, sources in group_sources.items():
            for name in siblings.get(group, {group}):
                info = infos.get(name)
                if info is None or not info.agent_name:
                    continue
                delivered.add(name)
                needed = {source for source in sources if name in source_readers[source]}
                updates_by_agent.setdefault(info.agent_name, set()).update(needed)
                if info.agent_name not in conn_info:
                    conn_info[info.agent_name] = info.conn_info_meta or info.meta

        if not updates_by_agent:
            return [], {}
        sources_payload = {
            name: {
                "info": self.client_info_bytes.get(name) or infos[name].serialize(),
                "temp_mapping": self._client_temp_mappings[name],
            }
            for names in updates_by_agent.values()
            for name in names
        }
        plan = {
            "sources": sources_payload,
            "destinations": {
                agent: {"sources": sorted(names), "conn_info": conn_info.get(agent, b"")}
                for agent, names in updates_by_agent.items()
            },
        }
        return sorted(delivered), plan

    @staticmethod
    def _instance_group(client_name: str) -> str:
        return client_name.rsplit("_R", 1)[0] if "_R" in client_name else client_name.rsplit("_", 1)[0]

    def _broadcast_grouped(self, plan: dict) -> tuple[int, int]:
        destinations = plan["destinations"]
        if not destinations:
            return 0, 0
        sources = plan["sources"]
        total_bytes = 0
        started = time.monotonic()
        for agent_name, entry in destinations.items():
            payload = encode(NotifKind.UPDATE_INFO, {name: sources[name] for name in entry["sources"]})
            total_bytes += len(payload)
            try:
                self.agent.send_notif(agent_name, payload)
            except Exception as exc:
                raise RuntimeError(
                    f"{self.server_name}: Failed to send update client infos to {agent_name}: {exc}"
                ) from exc
        elapsed = time.monotonic() - started
        psrl_logger.info(
            f"{self.server_name}: broadcast to {len(destinations)} agent(s), "
            f"{total_bytes / 1e6:.2f} MB in {elapsed:.3f}s."
        )
        return total_bytes, len(destinations)

    def shutdown(self):
        """Shutdown the meta server."""
        for agent_name in self.connected_clients:
            self.agent.remove_remote_agent(agent_name)
        self.agent.invalidate_local_metadata(self.server_ip, self.server_port)
