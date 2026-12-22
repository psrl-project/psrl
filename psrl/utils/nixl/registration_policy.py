"""Derive per-edge RDMA registration and CUDA IPC copyability from the NIXL comm plan."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from .nixl_spec import NIXLClientType

if TYPE_CHECKING:  # pragma: no cover
    from .comm_plan import NIXLCommPlan
    from .nixl_spec import NIXLClientInfo

_PLAN_FIELDS = ("push_to_ps_plan", "rollout_pull_from_ps_plan", "train_pull_from_ps_plan")


def _node_of(client_infos: Mapping[str, NIXLClientInfo], client: str) -> str | None:
    info = client_infos.get(client)
    node_ip = getattr(info, "node_ip", None) if info is not None else None
    return str(node_ip) if node_ip else None


def readers_by_source(plan: NIXLCommPlan) -> dict[str, dict[str, set[str]]]:
    """Invert all three plan directions into ``source -> key -> readers``."""
    inverted: dict[str, dict[str, set[str]]] = {}
    for field_name in _PLAN_FIELDS:
        for reader, key_plans in (getattr(plan, field_name, None) or {}).items():
            for key, per_source in key_plans.items():
                for source, shards in per_source.items():
                    if shards:
                        inverted.setdefault(source, {}).setdefault(key, set()).add(reader)
    return inverted


def descriptor_readers_by_source(plan: NIXLCommPlan) -> dict[str, dict[str, set[str]]]:
    """Return ``readers_by_source`` plus same-node peer-diffusion followers needing descriptors."""
    inverted = {
        source: {key: set(readers) for key, readers in keys.items()}
        for source, keys in readers_by_source(plan).items()
    }
    for client, per_key in (getattr(plan, "peer_groups", None) or {}).items():
        for key, per_shard in per_key.items():
            for group in per_shard.values():
                if group and client != group[0]:
                    inverted.setdefault(group[0], {}).setdefault(key, set()).add(client)
    return inverted


def needs_rdma_registration(
    plan: NIXLCommPlan,
    client_infos: Mapping[str, NIXLClientInfo],
    source: str,
    readers: dict[str, dict[str, set[str]]] | None = None,
) -> bool:
    """Return True if any reader of ``source`` is on another node or has unknown node identity."""
    per_key = (readers_by_source(plan) if readers is None else readers).get(source)
    if not per_key:
        return False
    source_node = _node_of(client_infos, source)
    if source_node is None:
        return True
    for key_readers in per_key.values():
        for reader in key_readers:
            if reader != source and _node_of(client_infos, reader) != source_node:
                return True
    return False


def sources_by_reader(plan: NIXLCommPlan, reader: str) -> dict[str, dict[str, list[tuple[int, ...]]]]:
    """Invert pull directions for ``reader`` into ``key -> source -> shards``, applying peer designates."""
    out: dict[str, dict[str, list[tuple[int, ...]]]] = {}
    for field_name in ("rollout_pull_from_ps_plan", "train_pull_from_ps_plan"):
        for key, per_source in (getattr(plan, field_name, None) or {}).get(reader, {}).items():
            for source, shards in per_source.items():
                if shards and source != reader:
                    out.setdefault(key, {}).setdefault(source, []).extend(shards)
    for key, per_shard in (getattr(plan, "peer_groups", None) or {}).get(reader, {}).items():
        for shard, group in per_shard.items():
            if not group or group[0] == reader:
                continue
            designate = group[0]
            shard_t = tuple(shard)
            for source, source_shards in list(out.get(key, {}).items()):
                if shard_t in source_shards:
                    source_shards.remove(shard_t)
                    if not source_shards:
                        del out[key][source]
                    break
            out.setdefault(key, {}).setdefault(designate, []).append(shard_t)
    return out


def all_sources_copyable(
    plan: NIXLCommPlan,
    client_infos: Mapping[str, NIXLClientInfo],
    reader: str,
) -> tuple[bool, str]:
    """Return whether every shard ``reader`` pulls is same-node and backed by a CUDA IPC handle."""
    node = _node_of(client_infos, reader)
    if node is None:
        return False, "reader node unknown"
    sources = sources_by_reader(plan, reader)
    if not sources:
        return False, "no pull plan entry"
    for key, per_source in sources.items():
        for source, shards in per_source.items():
            info = client_infos.get(source)
            if info is None:
                return False, f"source {source} unknown"
            if getattr(info, "type", None) not in (NIXLClientType.PUSH_SIDE, NIXLClientType.PULL_SIDE):
                return False, f"source {source} is not a data-plane source"
            if _node_of(client_infos, source) != node:
                return False, f"source {source} is on another node"
            tensor_info = info.tensor_infos.get(key)
            if tensor_info is None or not shards:
                return False, f"source {source} publishes no {key!r}"
            positions = {tuple(s): i for i, s in enumerate(tensor_info.sharding.shard_indices)}
            read_bases = tensor_info.read_bases or ()
            for shard in shards:
                pos = positions.get(tuple(shard))
                base = read_bases[pos] if pos is not None and pos < len(read_bases) else None
                if base is None:
                    return False, f"source {source} exposes no bytes for {key!r} shard {tuple(shard)}"
                if base not in info.ipc_regions:
                    return False, f"source {source} cannot export {key!r} shard {tuple(shard)}"
    return True, ""


def missing_exports_block_readers(
    plan: NIXLCommPlan | None,
    source: str,
    tensor_infos: Mapping[str, object],
    ipc_missing: frozenset[int],
    readers: dict[str, dict[str, set[str]]] | None = None,
) -> bool:
    """Return True if any reader pulls a shard of ``source`` whose allocation lacked an IPC handle."""
    if not ipc_missing:
        return False
    if plan is None:
        return True
    per_key = (descriptor_readers_by_source(plan) if readers is None else readers).get(source)
    if not per_key:
        return False
    for key, key_readers in per_key.items():
        info = tensor_infos.get(key)
        if info is None:
            continue
        positions = {tuple(s): i for i, s in enumerate(info.sharding.shard_indices)}
        read_bases = getattr(info, "read_bases", None) or ()
        for reader in key_readers:
            if reader == source:
                continue
            planned = (getattr(plan, "rollout_pull_from_ps_plan", None) or {}).get(reader, {}).get(key, {}).get(
                source
            ) or (getattr(plan, "train_pull_from_ps_plan", None) or {}).get(reader, {}).get(key, {}).get(source)
            shards = [tuple(s) for s in planned] if planned else list(positions)
            for shard in shards:
                pos = positions.get(shard)
                base = read_bases[pos] if pos is not None and pos < len(read_bases) else None
                if base is None or base in ipc_missing:
                    return True
    return False
