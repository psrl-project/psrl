"""Canonical MoE expert grouping: fold per-expert keys into one grouped key per (layer, projection)."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass

import torch

from psrl.utils.nixl.nixl_spec import NIXLSharding

_EXPERT_KEY = re.compile(r"^(?P<prefix>.+)\.experts\.(?P<expert>\d+)\.(?P<projection>.+)$")


@dataclass(frozen=True)
class GroupedShards:
    """A grouped MoE key whose local shards live in separate tensor storages."""

    shards: tuple[torch.Tensor, ...]
    shard_indices: tuple[tuple[int, ...], ...]
    shard_mesh: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if len(self.shards) != len(self.shard_indices):
            raise ValueError(
                f"GroupedShards has {len(self.shards)} tensors but {len(self.shard_indices)} shard indices."
            )

    @property
    def dtype(self) -> torch.dtype:
        return self.shards[0].dtype

    @property
    def device(self) -> torch.device:
        return self.shards[0].device


@dataclass(frozen=True)
class ExpertGrouping:
    """Grouped state dict, sharding dict, and expert-group count."""

    state_dict: dict[str, object]
    sharding_dict: dict[str, NIXLSharding]
    num_groups: int


def local_shards_of(entry: object, sharding: NIXLSharding) -> list[torch.Tensor]:
    """Return local shards aligned with ``sharding.shard_indices`` for a tensor or `GroupedShards`."""
    if not isinstance(entry, GroupedShards):
        return sharding.get_local_sharded_tensors(entry)
    if len(entry.shards) == len(sharding.shard_indices):
        return list(entry.shards)
    if len(sharding.shard_indices) < len(entry.shards):
        raise ValueError(
            f"grouped entry carries {len(entry.shards)} shards but sharding declares {len(sharding.shard_indices)}."
        )

    coarse = OrderedDict(entry.shard_mesh)
    fine = sharding.shard_mesh
    fine_dims = list(fine)
    for dim, count in coarse.items():
        if fine.get(dim, 1) % count:
            raise ValueError(f"Finer mesh {dict(fine)} does not refine {dict(coarse)} at dim {dim}.")
    if fine.get(0, 1) != coarse.get(0, 1):
        raise ValueError(f"Expert axis changed from {coarse.get(0)} to {fine.get(0)}.")
    scale = {dim: fine[dim] // coarse.get(dim, 1) for dim in fine_dims}
    inner = [dim for dim in fine_dims if dim != 0 and scale[dim] > 1]
    stored = dict(zip((tuple(i) for i in entry.shard_indices), entry.shards))

    cells = []
    for fine_index in sharding.shard_indices:
        by_dim = dict(zip(fine_dims, tuple(fine_index)))
        outer = tuple(by_dim.get(dim, 0) // scale.get(dim, 1) for dim in coarse)
        if outer not in stored:
            raise ValueError(f"No stored shard covers fine index {tuple(fine_index)} of a grouped key.")
        shard = stored[outer]
        for dim in inner:
            if shard.shape[dim - 1] % scale[dim]:
                raise ValueError(f"Dim {dim} of extent {shard.shape[dim - 1]} does not split into {scale[dim]} cells.")
            shard = shard.chunk(scale[dim], dim=dim - 1)[by_dim[dim] % scale[dim]]
        cells.append(shard)
    return cells


def entry_is_empty(entry: object) -> bool:
    """Return whether a tensor or `GroupedShards` holds no transferable bytes."""
    if isinstance(entry, GroupedShards):
        return all(shard.device.type == "meta" or shard.untyped_storage().nbytes() == 0 for shard in entry.shards)
    return entry.device.type == "meta" or entry.untyped_storage().nbytes() == 0


def group_expert_tensors(
    state_dict: dict[str, torch.Tensor],
    sharding_dict: dict[str, NIXLSharding],
    num_experts: int,
) -> ExpertGrouping:
    """Collapse per-expert keys into grouped keys with the global expert axis as dim 0."""
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")

    buckets: dict[str, list[tuple[int, str]]] = {}
    grouped_state: dict[str, object] = {}
    grouped_sharding: dict[str, NIXLSharding] = {}
    for key, tensor in state_dict.items():
        match = _EXPERT_KEY.match(key)
        if match is None:
            grouped_state[key] = tensor
            if key in sharding_dict:
                grouped_sharding[key] = sharding_dict[key]
        else:
            grouped_key = f"{match['prefix']}.experts.{match['projection']}"
            buckets.setdefault(grouped_key, []).append((int(match["expert"]), key))

    for grouped_key in sorted(buckets):
        members = sorted(buckets[grouped_key], key=lambda item: item[0])
        expert_ids = [eid for eid, _ in members]
        if len(set(expert_ids)) != len(expert_ids):
            raise ValueError(f"{grouped_key} has duplicate expert ids: {expert_ids}")
        if expert_ids[-1] >= num_experts:
            raise ValueError(f"{grouped_key} holds expert id {expert_ids[-1]}, outside {num_experts} experts.")

        reference = OrderedDict(sharding_dict[members[0][1]].shard_mesh)
        for _, member_key in members[1:]:
            mesh_k = OrderedDict(sharding_dict[member_key].shard_mesh)
            if mesh_k != reference:
                raise ValueError(
                    f"{grouped_key}: expert {member_key} has inner mesh {dict(mesh_k)}, expected {dict(reference)}."
                )

        # Prepend the global expert axis (dim 0) and drop degenerate count-1 inner dims.
        kept_dims = [dim for dim, count in reference.items() if count > 1]
        mesh: OrderedDict[int, int] = OrderedDict([(0, num_experts)])
        for dim in kept_dims:
            mesh[dim + 1] = reference[dim]
        ref_dims = list(reference)
        keep_pos = tuple(ref_dims.index(dim) for dim in kept_dims)

        shards: list[torch.Tensor] = []
        indices: list[tuple[int, ...]] = []
        for expert_id, member_key in members:
            member_sharding = sharding_dict[member_key]
            for inner_index, shard in zip(
                member_sharding.shard_indices,
                member_sharding.get_local_sharded_tensors(state_dict[member_key]),
            ):
                shards.append(shard)
                indices.append((expert_id, *(inner_index[p] for p in keep_pos)))

        order = sorted(range(len(indices)), key=lambda i: indices[i])
        grouped_state[grouped_key] = GroupedShards(
            shards=tuple(shards[i] for i in order),
            shard_indices=tuple(indices[i] for i in order),
            shard_mesh=tuple(mesh.items()),
        )
        grouped_sharding[grouped_key] = NIXLSharding(shard_mesh=mesh, shard_indices=[indices[i] for i in order])

    return ExpertGrouping(state_dict=grouped_state, sharding_dict=grouped_sharding, num_groups=len(buckets))


def grouping_report(keys: list[str]) -> dict[str, float | int]:
    """Count how many per-expert keys collapse into grouped keys."""
    expert_keys = [key for key in keys if _EXPERT_KEY.match(key)]
    groups = {
        f"{match['prefix']}.experts.{match['projection']}" for key in expert_keys if (match := _EXPERT_KEY.match(key))
    }
    keys_before = len(keys)
    keys_after = keys_before - len(expert_keys) + len(groups)
    return {
        "keys_before": keys_before,
        "keys_after": keys_after,
        "reduction": (keys_before / keys_after) if keys_after else 1.0,
        "expert_groups": len(groups),
    }
