"""Generic vLLM Direct Reload get_dest adapter for PSRL canonical weights."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

import torch
from torch.nn import Parameter

from psrl.utils.converter.base_converter import reshape_qkv_for_canonical
from psrl.utils.converter.model_mappings import is_qkv_weight, make_visual_qkv_tp_sharding
from psrl.utils.converter.plan_errors import (
    CacheInvalidError,
    DuplicateMetadataError,
    FallbackRequiredError,
    LoadPlanConversionError,
    SourceOverlapError,
    TargetCoverageError,
    TargetOverlapError,
    UnsupportedLayoutError,
)
from psrl.utils.converter.plan_metadata_adapter import (
    CanonicalSegment,
    HfWeightMeta,
    PlanSourceSlice,
    is_visual_qkv_name,
    metadata_signature,
    plan_fallback_reasons,
    plan_loads_with_metadata_adapter,
    split_canonical_segments,
)
from psrl.utils.converter.sharding_inference import (
    BoxSharding,
    ShardingInferenceError,
    box_extents,
    infer_sharding_from_box,
    validate_canonical_box,
)
from psrl.utils.converter.vllm_version import installed_vllm_version
from psrl.utils.nixl.nixl_spec import NIXLSharding

_EXPERT_KEY_PATTERN = re.compile(r"(?:^|\.)experts\.(\d+)\.")


@dataclass(frozen=True)
class TargetOwner:
    """A model parameter or buffer that may own a get_dest target view."""

    name: str
    tensor: torch.Tensor
    tensor_id: int
    is_parameter: bool
    storage_ptr: int
    storage_nbytes: int
    min_addr: int
    max_addr: int
    has_ckpt: bool
    fill_on_reload: bool
    real_numel: int | None


@dataclass
class SliceBinding:
    """One canonical shard write from a metadata source to a target view."""

    canonical_key: str
    source_hf_name: str
    source_box: tuple[tuple[int, int], ...]
    canonical_box: tuple[tuple[int, int], ...]
    canonical_global_shape: tuple[int, ...]
    normalized_global_shape: tuple[int, ...]
    normalized_shard_shape: tuple[int, ...]
    shard_mesh: OrderedDict[int, int]
    shard_index: tuple[int, ...]
    normalized_sharding: NIXLSharding
    base_shard_mesh: OrderedDict[int, int]
    base_shard_index: tuple[int, ...]
    base_replica_count: int | None
    target_view: torch.Tensor
    source_dtype: torch.dtype
    target_owner_names: tuple[str, ...]
    target_owner_ids: tuple[int, ...]
    normalized_target_view: torch.Tensor | None
    direct_eligible: bool
    cast_required: bool
    target_runs: tuple[tuple[int, int], ...] = ()
    receive_slices: tuple[slice, ...] | None = None


@dataclass
class CanonicalKeyRuntime:
    """Runtime description of one canonical key transfer."""

    key: str
    normalized_global_shape: tuple[int, ...]
    sharding: NIXLSharding
    mode: str
    unified_tensor: torch.Tensor
    bindings: list[SliceBinding]
    receive_bytes: int
    target_owner_names: tuple[str, ...]


@dataclass
class LoadPlanConversion:
    """Result of binding a vLLM LoadPlan to PSRL canonical dictionaries."""

    state_dict: dict[str, torch.Tensor]
    sharding_dict: dict[str, NIXLSharding]
    runtimes: dict[str, CanonicalKeyRuntime]
    metadata: tuple[HfWeightMeta, ...]
    no_local_write: tuple[str, ...]
    target_owner_names: tuple[str, ...]
    target_owners: dict[str, TargetOwner]


def _make_target_owner(name: str, tensor: torch.Tensor, *, is_parameter: bool) -> TargetOwner:
    storage = tensor.untyped_storage()
    storage_ptr = int(storage.data_ptr())
    storage_nbytes = int(storage.nbytes())
    min_addr, max_addr = _tensor_address_span(tensor)
    loader_numel = getattr(tensor, "weight_loader_numel", None)
    real_numel = int(loader_numel) if isinstance(loader_numel, int) else None
    return TargetOwner(
        name=name,
        tensor=tensor,
        tensor_id=id(tensor),
        is_parameter=is_parameter,
        storage_ptr=storage_ptr,
        storage_nbytes=storage_nbytes,
        min_addr=min_addr,
        max_addr=max_addr,
        has_ckpt=hasattr(tensor, "_ckpt"),
        fill_on_reload=bool(getattr(tensor, "fill_on_reload", False)),
        real_numel=real_numel,
    )


def collect_target_owners(model: torch.nn.Module) -> list[TargetOwner]:
    """Collect named parameters and persistent buffers with their storage spans."""
    owners: list[TargetOwner] = []
    for module_name, module in model.named_modules():
        for param_name, param in module._parameters.items():
            if param is None:
                continue
            name = f"{module_name}.{param_name}" if module_name else param_name
            owners.append(_make_target_owner(name, param, is_parameter=True))
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for buffer_name, buffer in module._buffers.items():
            if buffer is None or buffer_name in non_persistent:
                continue
            name = f"{module_name}.{buffer_name}" if module_name else buffer_name
            owners.append(_make_target_owner(name, buffer, is_parameter=False))
    return owners


def _tensor_address_span(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.numel() == 0:
        ptr = int(tensor.data_ptr())
        return ptr, ptr
    if any(stride < 0 for stride in tensor.stride()):
        raise UnsupportedLayoutError(f"Negative stride is not supported for target tensor {tuple(tensor.shape)!r}.")
    start = int(tensor.data_ptr())
    span = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))
    return start, start + span * tensor.element_size()


def tensor_byte_runs(tensor: torch.Tensor, *, max_runs: int = 1 << 18) -> list[tuple[int, int]]:
    """Return sorted half-open byte intervals covered by a tensor view."""
    if tensor.numel() == 0:
        return []
    if any(stride < 0 for stride in tensor.stride()):
        raise UnsupportedLayoutError("Negative stride views cannot be converted into byte runs.")
    itemsize = tensor.element_size()
    base = int(tensor.data_ptr())
    total_bytes = tensor.numel() * itemsize
    if tensor.is_contiguous():
        return [(base, base + total_bytes)]
    dims = sorted(
        ((size, stride) for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if size > 1),
        key=lambda item: -item[1],
    )
    run = 1
    while dims and dims[-1][1] == run:
        run *= dims.pop()[0]
    if prod(size for size, _ in dims) > max_runs:
        raise UnsupportedLayoutError(
            f"Tensor view with shape {tuple(tensor.shape)!r} and stride {tuple(tensor.stride())!r} "
            f"exceeds the byte-run limit {max_runs}."
        )
    if not dims:
        return [(base, base + run * itemsize)]
    offsets = [0]
    for size, stride in dims:
        offsets = [offset + index * stride for offset in offsets for index in range(size)]
    intervals = sorted((base + offset * itemsize, base + (offset + run) * itemsize) for offset in offsets)
    return _merge_intervals(intervals)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _uncovered_intervals(runs: list[tuple[int, int]], covered: list[tuple[int, int]]) -> list[tuple[int, int]]:
    gaps: list[tuple[int, int]] = []
    for start, end in runs:
        cursor = start
        for covered_start, covered_end in covered:
            if covered_end <= cursor:
                continue
            if covered_start >= end:
                break
            if covered_start > cursor:
                gaps.append((cursor, min(covered_start, end)))
            cursor = max(cursor, covered_end)
            if cursor >= end:
                break
        if cursor < end:
            gaps.append((cursor, end))
    return gaps


def _shape_only_normalization(
    name: str,
    shape: tuple[int, ...],
    sharding: NIXLSharding,
    model_info: dict[str, Any],
) -> tuple[tuple[int, ...], NIXLSharding]:
    if not is_qkv_weight(name) or len(shape) not in (1, 2):
        return shape, sharding
    param = Parameter(torch.empty(shape, dtype=torch.float32, device="meta"), requires_grad=False)
    normalized, new_sharding = reshape_qkv_for_canonical(name, param, sharding, model_info)
    return tuple(normalized.shape), new_sharding


def _normalize_target_view(
    name: str,
    target_view: torch.Tensor,
    sharding: NIXLSharding,
    model_info: dict[str, Any],
) -> tuple[torch.Tensor, NIXLSharding]:
    if not is_qkv_weight(name) or target_view.ndim not in (1, 2):
        return target_view, sharding
    return reshape_qkv_for_canonical(name, target_view, sharding, model_info)


def _infer_visual_qkv_box_sharding(
    canonical_global_shape: tuple[int, ...],
    canonical_box: tuple[tuple[int, int], ...],
    *,
    tp_size: int,
    tp_rank: int,
) -> BoxSharding:
    """Infer visual QKV box sharding, including Q/K/V head-group TP ownership."""
    try:
        return infer_sharding_from_box(
            canonical_global_shape,
            canonical_box,
            tp_size=tp_size,
            tp_rank=tp_rank,
            validate_tp_rank=False,
        )
    except ShardingInferenceError as error:
        if error.code != "INCOMPATIBLE_TP":
            raise
        general_error = error
    if len(canonical_global_shape) != 3:
        raise general_error
    global_heads = canonical_global_shape[0]
    local_heads = canonical_box[0][1] - canonical_box[0][0]
    for dim in range(1, 3):
        if canonical_box[dim] != (0, canonical_global_shape[dim]):
            raise general_error
    expected = make_visual_qkv_tp_sharding(tp_size=tp_size, tp_rank=tp_rank)
    expected_mesh = next(iter(expected.shard_mesh.values()))
    if global_heads % expected_mesh != 0 or local_heads != global_heads // expected_mesh:
        raise UnsupportedLayoutError(
            f"Visual QKV local head count {local_heads} does not match head-group TP mesh {expected_mesh} "
            f"for global heads {global_heads} at tp_size={tp_size}."
        )
    start = canonical_box[0][0]
    if start % local_heads != 0:
        raise UnsupportedLayoutError(f"Visual QKV box start {start} is not aligned to local head count {local_heads}.")
    shard_index = start // local_heads
    expected_indices = {index[0] for index in expected.shard_indices}
    if shard_index not in expected_indices:
        raise UnsupportedLayoutError(
            f"Visual QKV head shard {shard_index} is not owned by tp_rank={tp_rank}. "
            f"Expected shards {sorted(expected_indices)!r}."
        )
    shard_mesh = OrderedDict([(0, expected_mesh)])
    sharding = NIXLSharding(shard_mesh=shard_mesh, shard_indices=[(shard_index,)])
    return BoxSharding(
        sharding=sharding,
        shard_mesh=shard_mesh,
        shard_indices=((shard_index,),),
        sharded_dims=(0,),
        replica_count=1,
        local_shape=box_extents(canonical_box),
    )


def _find_target_owners(
    target_view: torch.Tensor,
    owners_by_storage: dict[int, list[TargetOwner]],
) -> tuple[tuple[str, ...], tuple[int, ...], torch.Tensor | None]:
    storage_ptr = int(target_view.untyped_storage().data_ptr())
    candidates = owners_by_storage.get(storage_ptr, [])
    if not candidates:
        raise UnsupportedLayoutError(
            f"Target view at storage {storage_ptr} is not owned by any model parameter or buffer."
        )
    min_addr, max_addr = _tensor_address_span(target_view)
    containing = [
        owner
        for owner in candidates
        if owner.min_addr <= min_addr and max_addr <= owner.max_addr and owner.max_addr >= owner.min_addr
    ]
    if not containing:
        raise UnsupportedLayoutError(
            f"Target view [{min_addr}, {max_addr}) is outside every model tensor on storage {storage_ptr}."
        )
    minimal_span = min(owner.max_addr - owner.min_addr for owner in containing)
    selected = [owner for owner in containing if owner.max_addr - owner.min_addr == minimal_span]
    names = tuple(dict.fromkeys(owner.name for owner in selected))
    tensor_ids = tuple(dict.fromkeys(owner.tensor_id for owner in selected))
    owner_tensor = selected[0].tensor
    return names, tensor_ids, owner_tensor


def _source_identity(binding: SliceBinding) -> tuple[str, tuple[tuple[int, int], ...], str]:
    return binding.source_hf_name, binding.source_box, str(binding.source_dtype)


def _canonical_expert_id(key: str) -> int | None:
    match = _EXPERT_KEY_PATTERN.search(key)
    return int(match.group(1)) if match else None


def _collect_local_expert_ids(model: torch.nn.Module, ep_size: int) -> set[int] | None:
    if ep_size <= 1:
        return None
    local_ids: set[int] | None = None
    for _, module in model.named_modules():
        expert_map = getattr(module, "_expert_map", None)
        if expert_map is None:
            manager = getattr(module, "expert_map_manager", None)
            if manager is not None:
                expert_map = getattr(manager, "expert_map", None)
        if expert_map is None:
            try:
                expert_map = module.expert_map
            except Exception:
                expert_map = None
        if not isinstance(expert_map, torch.Tensor) or expert_map.ndim != 1:
            continue
        ids = {int(global_id) for global_id, local in enumerate(expert_map.tolist()) if int(local) != -1}
        if ids:
            if local_ids is None:
                local_ids = set()
            local_ids.update(ids)
    return local_ids


class LoadPlanConverter:
    """Bind a vLLM LoadPlan to PSRL canonical state and sharding dictionaries."""

    def __init__(
        self,
        model: torch.nn.Module,
        metadata: Sequence[HfWeightMeta],
        model_info: dict[str, Any],
        *,
        tp_rank: int,
        tp_size: int,
        ep_rank: int = 0,
        ep_size: int = 1,
    ):
        if ep_size <= 0:
            raise ValueError(f"ep_size must be positive, got {ep_size}.")
        if not 0 <= ep_rank < ep_size:
            raise ValueError(f"ep_rank {ep_rank} is outside [0, {ep_size}).")
        self.model = model
        self.metadata = tuple(metadata)
        self.model_info = dict(model_info)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.local_expert_ids = _collect_local_expert_ids(model, self.ep_size)
        self.owners = collect_target_owners(model)
        self.owners_by_storage: dict[int, list[TargetOwner]] = {}
        for owner in self.owners:
            self.owners_by_storage.setdefault(owner.storage_ptr, []).append(owner)

    def convert(self, plan) -> LoadPlanConversion:
        seen_metadata: set[str] = set()
        duplicate_names: list[str] = []
        for item in self.metadata:
            if item.name in seen_metadata:
                duplicate_names.append(item.name)
            seen_metadata.add(item.name)
        if duplicate_names:
            raise DuplicateMetadataError(f"Duplicate metadata names: {duplicate_names[:8]!r}.")

        fallback_names: list[str] = []
        fallback_reasons = plan_fallback_reasons(plan)
        unsupported_reasons: list[str] = []
        no_local_write: list[str] = []
        bindings_by_key: OrderedDict[str, list[SliceBinding]] = OrderedDict()
        metadata_order: list[str] = []

        for meta in self.metadata:
            try:
                dests = plan.get_dest(meta.name)
            except KeyError as error:
                unsupported_reasons.append(f"{meta.name!r}: metadata is missing from the LoadPlan ({error}).")
                continue
            if dests is None:
                fallback_names.append(meta.name)
                continue
            if len(dests) == 0:
                no_local_write.append(meta.name)
                continue
            for box, dst_view in dests:
                if not isinstance(dst_view, torch.Tensor):
                    reason = f"{meta.name!r}: get_dest returned non-tensor {type(dst_view).__name__}."
                    unsupported_reasons.append(reason)
                    continue
                try:
                    _, normalized_box = validate_canonical_box(meta.shape, box, name=f"{meta.name}.box")
                    segments = split_canonical_segments(meta, normalized_box, dst_view, self.model_info)
                except (ShardingInferenceError, LoadPlanConversionError) as error:
                    unsupported_reasons.append(f"{meta.name!r}: {error}")
                    continue
                for segment in segments:
                    try:
                        self._validate_ep_ownership(segment.canonical_key)
                        binding = self._build_binding(meta, segment)
                    except (ShardingInferenceError, LoadPlanConversionError) as error:
                        unsupported_reasons.append(f"{meta.name!r} -> {segment.canonical_key!r}: {error}")
                        continue
                    if segment.canonical_key not in bindings_by_key:
                        bindings_by_key[segment.canonical_key] = []
                        metadata_order.append(segment.canonical_key)
                    bindings_by_key[segment.canonical_key].append(binding)

        if fallback_names:
            raise FallbackRequiredError(fallback_names, fallback_reasons)
        if unsupported_reasons:
            preview = unsupported_reasons[:8]
            raise UnsupportedLayoutError(f"{len(unsupported_reasons)} get_dest layout error(s): {preview!r}.")

        if not bindings_by_key:
            raise LoadPlanConversionError("get_dest returned no local writes for any metadata entry.")

        runtimes: OrderedDict[str, CanonicalKeyRuntime] = OrderedDict()
        state_dict: dict[str, torch.Tensor] = {}
        sharding_dict: dict[str, NIXLSharding] = {}
        for key in metadata_order:
            runtime, _ = self._build_key_runtime(key, bindings_by_key[key])
            runtimes[key] = runtime
            state_dict[key] = runtime.unified_tensor
            sharding_dict[key] = runtime.sharding

        self._validate_source_overlaps(runtimes)
        self._validate_target_overlaps(runtimes)
        self._validate_target_coverage(runtimes)

        mark_names = sorted({name for runtime in runtimes.values() for name in runtime.target_owner_names})
        return LoadPlanConversion(
            state_dict=state_dict,
            sharding_dict=sharding_dict,
            runtimes=dict(runtimes),
            metadata=self.metadata,
            no_local_write=tuple(no_local_write),
            target_owner_names=tuple(mark_names),
            target_owners={owner.name: owner for owner in self.owners},
        )

    def _validate_ep_ownership(self, canonical_key: str) -> None:
        expert_id = _canonical_expert_id(canonical_key)
        if expert_id is None or self.ep_size <= 1:
            return
        if self.local_expert_ids is None:
            raise UnsupportedLayoutError(
                f"Cannot validate EP ownership for {canonical_key!r}. "
                f"No expert map was found on the model for ep_rank={self.ep_rank} ep_size={self.ep_size}."
            )
        if expert_id not in self.local_expert_ids:
            raise UnsupportedLayoutError(
                f"Expert {expert_id} in {canonical_key!r} is not owned by ep_rank={self.ep_rank}."
            )

    def _build_binding(self, meta: HfWeightMeta, segment: CanonicalSegment) -> SliceBinding:
        canonical_global_shape, canonical_box = validate_canonical_box(
            segment.canonical_global_shape,
            segment.canonical_box,
            name=f"{segment.canonical_key}.box",
        )
        if is_visual_qkv_name(segment.canonical_key):
            box_sharding = _infer_visual_qkv_box_sharding(
                canonical_global_shape,
                canonical_box,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
            )
        else:
            box_sharding = infer_sharding_from_box(
                canonical_global_shape,
                canonical_box,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                validate_tp_rank=False,
            )
        normalized_global_shape, _ = _shape_only_normalization(
            segment.canonical_key,
            canonical_global_shape,
            NIXLSharding.default(),
            self.model_info,
        )
        normalized_shard_shape, normalized_sharding = _shape_only_normalization(
            segment.canonical_key,
            box_extents(canonical_box),
            box_sharding.sharding,
            self.model_info,
        )
        self._validate_normalized_shapes(
            segment.canonical_key,
            normalized_global_shape,
            normalized_shard_shape,
            normalized_sharding,
        )
        target_owner_names, target_owner_ids, _owner_tensor = _find_target_owners(
            segment.target_view,
            self.owners_by_storage,
        )
        cast_required = segment.target_view.dtype != meta.dtype
        normalized_target_view: torch.Tensor | None = None
        direct_eligible = False
        if not cast_required:
            try:
                candidate_view, candidate_sharding = _normalize_target_view(
                    segment.canonical_key,
                    segment.target_view,
                    box_sharding.sharding,
                    self.model_info,
                )
            except Exception as error:
                raise UnsupportedLayoutError(
                    f"Shape normalization failed for {segment.canonical_key!r}: {error}"
                ) from error
            same_storage = (
                candidate_view.untyped_storage().data_ptr() == segment.target_view.untyped_storage().data_ptr()
            )
            same_pointer = candidate_view.data_ptr() == segment.target_view.data_ptr()
            shape_matches = tuple(candidate_view.shape) == normalized_shard_shape
            contiguous = candidate_view.is_contiguous() and segment.target_view.is_contiguous()
            sharding_matches = (
                tuple(candidate_sharding.shard_mesh.items()) == tuple(normalized_sharding.shard_mesh.items())
                and candidate_sharding.shard_indices == normalized_sharding.shard_indices
            )
            if same_storage and same_pointer and shape_matches and contiguous and sharding_matches:
                normalized_target_view = candidate_view
                direct_eligible = True
        shard_indices = normalized_sharding.shard_indices[0]
        return SliceBinding(
            canonical_key=segment.canonical_key,
            source_hf_name=meta.name,
            source_box=segment.source_box,
            canonical_box=canonical_box,
            canonical_global_shape=canonical_global_shape,
            normalized_global_shape=normalized_global_shape,
            normalized_shard_shape=normalized_shard_shape,
            shard_mesh=OrderedDict(normalized_sharding.shard_mesh),
            shard_index=shard_indices,
            normalized_sharding=normalized_sharding,
            base_shard_mesh=OrderedDict(box_sharding.shard_mesh),
            base_shard_index=box_sharding.shard_indices[0],
            base_replica_count=box_sharding.replica_count,
            target_view=segment.target_view,
            source_dtype=meta.dtype,
            target_owner_names=target_owner_names,
            target_owner_ids=target_owner_ids,
            normalized_target_view=normalized_target_view,
            direct_eligible=direct_eligible,
            cast_required=cast_required,
            target_runs=tuple(tensor_byte_runs(segment.target_view)),
        )

    def _validate_normalized_shapes(
        self,
        key: str,
        normalized_global_shape: tuple[int, ...],
        normalized_shard_shape: tuple[int, ...],
        sharding: NIXLSharding,
    ) -> None:
        if len(normalized_global_shape) != len(normalized_shard_shape):
            raise UnsupportedLayoutError(
                f"Normalized global rank {len(normalized_global_shape)} does not match shard rank "
                f"{len(normalized_shard_shape)} for {key!r}."
            )
        expected_shard_shape: list[int] = []
        mesh = sharding.shard_mesh
        for dim, size in enumerate(normalized_global_shape):
            count = mesh.get(dim, 1)
            if size % count != 0:
                raise UnsupportedLayoutError(
                    f"Normalized dim {dim} size {size} is not divisible by shard count {count} for {key!r}."
                )
            expected_shard_shape.append(size // count)
        if tuple(expected_shard_shape) != tuple(normalized_shard_shape):
            raise UnsupportedLayoutError(
                f"Normalized shard shape {normalized_shard_shape!r} does not match "
                f"canonical global shape {normalized_global_shape!r} and sharding {dict(mesh)!r} for {key!r}."
            )

    def _build_key_runtime(
        self,
        key: str,
        bindings: list[SliceBinding],
    ) -> tuple[CanonicalKeyRuntime, int]:
        unique_bindings: list[SliceBinding] = []
        dedup_keys: set[tuple] = set()
        source_by_target: dict[tuple, tuple] = {}
        dedup_count = 0
        for binding in bindings:
            source_identity = _source_identity(binding)
            target_geometry = (
                binding.canonical_box,
                int(binding.target_view.data_ptr()),
                tuple(binding.target_view.shape),
                tuple(binding.target_view.stride()),
                str(binding.target_view.dtype),
            )
            geometry = (target_geometry, source_identity)
            if geometry in dedup_keys:
                dedup_count += 1
                continue
            previous_source = source_by_target.get(target_geometry)
            if previous_source is not None and previous_source != source_identity:
                raise SourceOverlapError(
                    f"Canonical key {key!r} maps one target region from conflicting sources "
                    f"{previous_source!r} and {source_identity!r}."
                )
            source_by_target[target_geometry] = source_identity
            dedup_keys.add(geometry)
            unique_bindings.append(binding)
        if not unique_bindings:
            raise LoadPlanConversionError(f"No bindings remain for canonical key {key!r}.")

        first = unique_bindings[0]
        mesh_items = tuple(first.shard_mesh.items())
        for binding in unique_bindings[1:]:
            if tuple(binding.shard_mesh.items()) != mesh_items:
                raise UnsupportedLayoutError(f"Inconsistent shard mesh for canonical key {key!r}.")
            if binding.normalized_shard_shape != first.normalized_shard_shape:
                raise UnsupportedLayoutError(f"Inconsistent shard shape for canonical key {key!r}.")
            if binding.normalized_global_shape != first.normalized_global_shape:
                raise UnsupportedLayoutError(f"Inconsistent global shape for canonical key {key!r}.")

        by_index: dict[tuple[int, ...], SliceBinding] = {}
        for binding in unique_bindings:
            previous = by_index.get(binding.shard_index)
            if previous is not None:
                if previous.canonical_box != binding.canonical_box:
                    raise SourceOverlapError(
                        f"Shard {binding.shard_index!r} of {key!r} maps to conflicting source boxes "
                        f"{previous.canonical_box!r} and {binding.canonical_box!r}."
                    )
                if _source_identity(previous) != _source_identity(binding):
                    raise SourceOverlapError(
                        f"Shard {binding.shard_index!r} of {key!r} maps to conflicting sources "
                        f"{_source_identity(previous)!r} and {_source_identity(binding)!r}."
                    )
            else:
                by_index[binding.shard_index] = binding

        sorted_indices = sorted(by_index)
        self._validate_tp_context(key, unique_bindings)
        mesh = OrderedDict(mesh_items)
        sharding = NIXLSharding(shard_mesh=mesh, shard_indices=sorted_indices)
        owner_names = tuple(sorted({name for binding in unique_bindings for name in binding.target_owner_names}))

        direct_mode = len(unique_bindings) == 1 and unique_bindings[0].direct_eligible
        if direct_mode:
            binding = unique_bindings[0]
            if binding.normalized_target_view is None:
                raise LoadPlanConversionError(f"Direct binding for {key!r} has no normalized target view.")
            runtime = CanonicalKeyRuntime(
                key=key,
                normalized_global_shape=first.normalized_global_shape,
                sharding=sharding,
                mode="direct",
                unified_tensor=binding.normalized_target_view,
                bindings=unique_bindings,
                receive_bytes=0,
                target_owner_names=owner_names,
            )
            return runtime, dedup_count

        receive_shape = self._receive_tensor_shape(
            key,
            first.normalized_global_shape,
            first.normalized_shard_shape,
            mesh,
            sorted_indices,
        )
        device = first.target_view.device
        receive_tensor = torch.empty(receive_shape, dtype=first.source_dtype, device=device)
        self._assign_receive_slices(key, unique_bindings, mesh, first.normalized_shard_shape, sorted_indices)
        self._validate_receive_layout(key, receive_tensor, sharding, unique_bindings)
        receive_bytes = receive_tensor.numel() * receive_tensor.element_size()
        runtime = CanonicalKeyRuntime(
            key=key,
            normalized_global_shape=first.normalized_global_shape,
            sharding=sharding,
            mode="receive",
            unified_tensor=receive_tensor,
            bindings=unique_bindings,
            receive_bytes=receive_bytes,
            target_owner_names=owner_names,
        )
        return runtime, dedup_count

    def _validate_tp_context(self, key: str, bindings: list[SliceBinding]) -> None:
        first = bindings[0]
        base_mesh = first.base_shard_mesh
        for binding in bindings[1:]:
            if binding.base_shard_mesh != base_mesh:
                raise UnsupportedLayoutError(f"Inconsistent base TP mesh for canonical key {key!r}.")
            if binding.base_replica_count != first.base_replica_count:
                raise UnsupportedLayoutError(f"Inconsistent replica count for canonical key {key!r}.")
        if not base_mesh:
            if any(binding.base_shard_index != (0,) for binding in bindings):
                raise UnsupportedLayoutError(f"Unexpected shard index for replicated canonical key {key!r}.")
            return
        if len(base_mesh) == 1 and next(iter(base_mesh.values())) == 3 * self.tp_size and is_visual_qkv_name(key):
            expected = set(make_visual_qkv_tp_sharding(tp_size=self.tp_size, tp_rank=self.tp_rank).shard_indices)
            actual = {binding.base_shard_index for binding in bindings}
            if actual != expected:
                raise UnsupportedLayoutError(
                    f"Visual QKV {key!r} local shard set {sorted(actual)!r} does not match "
                    f"expected TP ownership {sorted(expected)!r} for tp_rank={self.tp_rank}."
                )
        if len(base_mesh) != 1:
            raise UnsupportedLayoutError(f"Multiple base sharded dims are unsupported for {key!r}.")
        dim, shard_count = next(iter(base_mesh.items()))
        replica_count = first.base_replica_count or 1
        distinct_indices = sorted({binding.base_shard_index for binding in bindings})
        for binding in bindings:
            if len(binding.base_shard_index) != 1 or binding.base_shard_index[0] >= shard_count:
                raise UnsupportedLayoutError(
                    f"Source shard index {binding.base_shard_index!r} exceeds count {shard_count} "
                    f"at dim {dim} for {key!r}."
                )
        if len(distinct_indices) == 1:
            expected = self.tp_rank // replica_count
            actual = distinct_indices[0][0]
            if actual != expected:
                raise UnsupportedLayoutError(
                    f"Source shard index {actual} does not match tp_rank={self.tp_rank} "
                    f"with replica_count={replica_count} at dim {dim} for {key!r}."
                )
            return
        if replica_count != 1:
            raise UnsupportedLayoutError(
                f"Multiple local shards with replicated TP context are unsupported for {key!r}."
            )

    def _receive_tensor_shape(
        self,
        key: str,
        normalized_global_shape: tuple[int, ...],
        normalized_shard_shape: tuple[int, ...],
        mesh: OrderedDict[int, int],
        indices: list[tuple[int, ...]],
    ) -> tuple[int, ...]:
        shape: list[int] = []
        for dim, shard_size in enumerate(normalized_shard_shape):
            if dim in mesh:
                position = list(mesh.keys()).index(dim)
                distinct = len({index[position] for index in indices})
                shape.append(shard_size * distinct)
            else:
                shape.append(normalized_global_shape[dim])
        return tuple(shape)

    def _assign_receive_slices(
        self,
        key: str,
        bindings: list[SliceBinding],
        mesh: OrderedDict[int, int],
        shard_shape: tuple[int, ...],
        indices: list[tuple[int, ...]],
    ) -> None:
        mesh_dims = list(mesh.keys())
        value_positions: dict[int, dict[int, int]] = {}
        for position, dim in enumerate(mesh_dims):
            values = sorted({index[position] for index in indices})
            value_positions[dim] = {value: ordinal for ordinal, value in enumerate(values)}
        for binding in bindings:
            slices: list[slice] = [slice(None)] * len(shard_shape)
            for position, dim in enumerate(mesh_dims):
                ordinal = value_positions[dim][binding.shard_index[position]]
                start = ordinal * shard_shape[dim]
                slices[dim] = slice(start, start + shard_shape[dim])
            binding.receive_slices = tuple(slices)
            recv_numel = prod(shard_shape[dim] for dim in range(len(shard_shape)))
            if recv_numel != binding.target_view.numel():
                raise UnsupportedLayoutError(
                    f"Receive shard elements {recv_numel} do not match target view elements "
                    f"{binding.target_view.numel()} for {key!r}."
                )

    def _validate_receive_layout(
        self,
        key: str,
        receive_tensor: torch.Tensor,
        sharding: NIXLSharding,
        bindings: list[SliceBinding],
    ) -> None:
        local_shards = sharding.get_local_sharded_tensors(receive_tensor)
        if len(local_shards) != len(sharding.shard_indices):
            raise UnsupportedLayoutError(
                f"Receive tensor for {key!r} split into {len(local_shards)} shards, "
                f"expected {len(sharding.shard_indices)}."
            )
        shard_shape = bindings[0].normalized_shard_shape
        for shard in local_shards:
            if tuple(shard.shape) != tuple(shard_shape):
                raise UnsupportedLayoutError(
                    f"Receive shard shape {tuple(shard.shape)!r} does not match expected {shard_shape!r} for {key!r}."
                )
            if shard.untyped_storage().data_ptr() != receive_tensor.untyped_storage().data_ptr():
                raise UnsupportedLayoutError(f"Receive shard for {key!r} copied storage.")
        for binding in bindings:
            assert binding.receive_slices is not None, "receive_slices must be assigned before validation."
            view = receive_tensor[binding.receive_slices]
            if tuple(view.shape) != tuple(shard_shape):
                raise UnsupportedLayoutError(
                    f"Receive slice shape {tuple(view.shape)!r} does not match expected {shard_shape!r} for {key!r}."
                )
            if view.numel() != binding.target_view.numel():
                raise UnsupportedLayoutError(
                    f"Receive slice elements {view.numel()} do not match target elements "
                    f"{binding.target_view.numel()} for {key!r}."
                )

    def _validate_source_overlaps(self, runtimes: dict[str, CanonicalKeyRuntime]) -> None:
        for key, runtime in runtimes.items():
            bindings = runtime.bindings
            for left_index in range(len(bindings)):
                for right_index in range(left_index + 1, len(bindings)):
                    left = bindings[left_index]
                    right = bindings[right_index]
                    if not _boxes_overlap(left.canonical_box, right.canonical_box):
                        continue
                    same_write = (
                        left.shard_index == right.shard_index
                        and left.canonical_box == right.canonical_box
                        and _source_identity(left) == _source_identity(right)
                    )
                    if same_write:
                        continue
                    raise SourceOverlapError(
                        f"Canonical key {key!r} has overlapping source boxes "
                        f"{left.canonical_box!r} and {right.canonical_box!r}."
                    )

    def _validate_target_overlaps(self, runtimes: dict[str, CanonicalKeyRuntime]) -> None:
        segments: list[tuple[int, int, str, int]] = []
        for key, runtime in runtimes.items():
            for binding_index, binding in enumerate(runtime.bindings):
                for start, end in binding.target_runs:
                    segments.append((start, end, key, binding_index))
        segments.sort(key=lambda item: (item[0], item[1]))
        active: list[tuple[int, int, str, int]] = []
        for start, end, key, binding_index in segments:
            active = [item for item in active if item[1] > start]
            for active_start, active_end, active_key, active_binding in active:
                if active_key == key and active_binding == binding_index:
                    continue
                raise TargetOverlapError(
                    f"Target write overlap between {key!r} binding {binding_index} and "
                    f"{active_key!r} binding {active_binding} at bytes [{max(start, active_start)}, "
                    f"{min(end, active_end)})."
                )
            active.append((start, end, key, binding_index))

    def _owner_required(self, owner: TargetOwner, targeted_ids: set[int], required_names: set[str] | None) -> bool:
        if owner.tensor_id in targeted_ids:
            return True
        if not owner.has_ckpt:
            return False
        if owner.is_parameter:
            return True
        if required_names is None:
            return True
        return owner.name in required_names

    @staticmethod
    def _padding_allowed(
        owner: TargetOwner,
        merged: list[tuple[int, int]],
        uncovered: list[tuple[int, int]],
        targeted_ids: set[int],
    ) -> bool:
        if owner.tensor_id not in targeted_ids or not uncovered:
            return False
        span_start = owner.min_addr
        span_end = owner.max_addr
        if owner.real_numel is not None and owner.tensor.is_contiguous():
            base = int(owner.tensor.data_ptr())
            itemsize = owner.tensor.element_size()
            real_end = base + owner.real_numel * itemsize
            total_end = base + owner.tensor.numel() * itemsize
            if real_end > total_end or span_start != base or span_end != total_end:
                return False
            return all(start >= real_end and end <= total_end for start, end in uncovered)
        covered_runs = [run for run in merged if run[1] > span_start and run[0] < span_end]
        if not covered_runs:
            return False
        clipped = [(max(start, span_start), min(end, span_end)) for start, end in covered_runs]
        clipped = [run for run in clipped if run[1] > run[0]]
        if not clipped:
            return False
        last_end = max(end for _, end in clipped)
        return uncovered == [(last_end, span_end)] and last_end > span_start

    def _validate_target_coverage(self, runtimes: dict[str, CanonicalKeyRuntime]) -> None:
        all_runs = sorted(
            run for runtime in runtimes.values() for binding in runtime.bindings for run in binding.target_runs
        )
        merged = _merge_intervals(all_runs)
        targeted_ids = {
            owner_id
            for runtime in runtimes.values()
            for binding in runtime.bindings
            for owner_id in binding.target_owner_ids
        }
        required_names_value = getattr(self.model, "_required_params", None)
        required_names = None if required_names_value is None else set(required_names_value)
        missing: dict[str, int] = {}
        checked_ids: set[int] = set()
        for owner in self.owners:
            if owner.tensor_id in checked_ids:
                continue
            if not self._owner_required(owner, targeted_ids, required_names):
                continue
            checked_ids.add(owner.tensor_id)
            try:
                owner_runs = tensor_byte_runs(owner.tensor)
            except UnsupportedLayoutError as error:
                raise TargetCoverageError({owner.name: -1}) from error
            uncovered = _uncovered_intervals(owner_runs, merged)
            gaps = sum(end - start for start, end in uncovered)
            if gaps == 0:
                continue
            if owner.fill_on_reload and self._padding_allowed(owner, merged, uncovered, targeted_ids):
                continue
            related_names = [alias.name for alias in self.owners if alias.tensor_id == owner.tensor_id]
            for name in related_names:
                missing[name] = gaps
        if missing:
            raise TargetCoverageError(missing)


def _boxes_overlap(left: tuple[tuple[int, int], ...], right: tuple[tuple[int, int], ...]) -> bool:
    if len(left) != len(right):
        return True
    for (left_start, left_stop), (right_start, right_stop) in zip(left, right, strict=True):
        if left_stop <= right_start or right_stop <= left_start:
            return False
    return True


def build_conversion_from_load_plan(
    model: torch.nn.Module,
    metadata: Sequence[HfWeightMeta],
    model_info: dict[str, Any],
    plan,
    *,
    tp_rank: int,
    tp_size: int,
    ep_rank: int = 0,
    ep_size: int = 1,
) -> LoadPlanConversion:
    """Convert a model using an already planned vLLM LoadPlan."""
    converter = LoadPlanConverter(
        model,
        metadata,
        model_info,
        tp_rank=tp_rank,
        tp_size=tp_size,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    return converter.convert(plan)


@dataclass(frozen=True)
class TensorLayoutSnapshot:
    """Identity and layout snapshot for a target model tensor."""

    name: str
    tensor_id: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    storage_offset: int
    storage_ptr: int
    storage_nbytes: int

    @classmethod
    def capture(cls, name: str, tensor: torch.Tensor) -> TensorLayoutSnapshot:
        storage = tensor.untyped_storage()
        return cls(
            name=name,
            tensor_id=id(tensor),
            shape=tuple(int(size) for size in tensor.shape),
            stride=tuple(int(item) for item in tensor.stride()),
            dtype=tensor.dtype,
            storage_offset=int(tensor.storage_offset()),
            storage_ptr=int(storage.data_ptr()),
            storage_nbytes=int(storage.nbytes()),
        )


@dataclass(frozen=True)
class ViewSnapshot:
    """Storage and geometry snapshot for one runtime tensor view."""

    storage_ptr: int
    data_ptr: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype

    @classmethod
    def capture(cls, tensor: torch.Tensor) -> ViewSnapshot:
        return cls(
            storage_ptr=int(tensor.untyped_storage().data_ptr()),
            data_ptr=int(tensor.data_ptr()),
            shape=tuple(int(size) for size in tensor.shape),
            stride=tuple(int(item) for item in tensor.stride()),
            dtype=tensor.dtype,
        )


def _freeze_parallel_key(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze_parallel_key(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_parallel_key(item) for item in value)
    if isinstance(value, torch.dtype):
        return str(value)
    return value


def _get_model_tensor(model: torch.nn.Module, name: str) -> torch.Tensor | None:
    parent_path, separator, attr = name.rpartition(".")
    if separator:
        try:
            parent = model.get_submodule(parent_path)
        except AttributeError:
            return None
    else:
        parent = model
    if attr in parent._parameters and parent._parameters[attr] is not None:
        return parent._parameters[attr]
    if attr in parent._buffers and parent._buffers[attr] is not None:
        return parent._buffers[attr]
    return None


class LoadPlanState:
    """Cached get_dest conversion and validation data for one vLLM model."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        metadata: tuple[HfWeightMeta, ...],
        parallel_key: Any,
        conversion: LoadPlanConversion,
        model_info: dict[str, Any] | None = None,
        source_slices: Sequence[PlanSourceSlice] = (),
        metadata_expanded: bool = False,
        raw_plan_error: Exception | None = None,
    ):
        self.model_id = id(model)
        self.model_qualname = f"{type(model).__module__}.{type(model).__qualname__}"
        self.metadata_signature = metadata_signature(metadata)
        self.model_info_signature = None if model_info is None else _freeze_parallel_key(model_info)
        self.vllm_version = installed_vllm_version()
        self.source_slices = tuple(source_slices)
        self.metadata_expanded = bool(metadata_expanded)
        self.raw_plan_error = raw_plan_error
        self.parallel_key = _freeze_parallel_key(parallel_key)
        self.conversion = conversion
        self.state_dict = conversion.state_dict
        self.sharding_dict = conversion.sharding_dict
        ckpt_names = getattr(model, "_ckpt_param_names", None)
        self.ckpt_name_signature = None if ckpt_names is None else tuple(sorted(ckpt_names))
        self.owner_snapshots = self._capture_owner_snapshots(model, conversion)
        self.view_snapshots = self._capture_view_snapshots(conversion)
        self.plan_window_open = False

    @staticmethod
    def _capture_owner_snapshots(
        model: torch.nn.Module, conversion: LoadPlanConversion
    ) -> dict[str, TensorLayoutSnapshot]:
        snapshots: dict[str, TensorLayoutSnapshot] = {}
        for name in sorted(conversion.target_owner_names):
            owner = conversion.target_owners.get(name)
            if owner is None:
                continue
            tensor = _get_model_tensor(model, name)
            if tensor is None:
                continue
            snapshots[name] = TensorLayoutSnapshot.capture(name, tensor)
        return snapshots

    @staticmethod
    def _capture_view_snapshots(conversion: LoadPlanConversion) -> dict[str, ViewSnapshot]:
        snapshots: dict[str, ViewSnapshot] = {}
        for key, runtime in conversion.runtimes.items():
            if runtime.mode == "receive":
                snapshots[f"receive:{key}"] = ViewSnapshot.capture(runtime.unified_tensor)
            for index, binding in enumerate(runtime.bindings):
                view = binding.normalized_target_view
                if view is None:
                    view = binding.target_view
                snapshots[f"target:{key}:{index}"] = ViewSnapshot.capture(view)
        return snapshots

    def matches(
        self,
        model: torch.nn.Module,
        metadata: Sequence[HfWeightMeta],
        parallel_key: Any,
        model_info: dict[str, Any] | None = None,
    ) -> bool:
        """Return whether cached plan inputs still match the live model."""
        if id(model) != self.model_id:
            return False
        if f"{type(model).__module__}.{type(model).__qualname__}" != self.model_qualname:
            return False
        if metadata_signature(metadata) != self.metadata_signature:
            return False
        if _freeze_parallel_key(parallel_key) != self.parallel_key:
            return False
        current_info = None if model_info is None else _freeze_parallel_key(model_info)
        if current_info != self.model_info_signature:
            return False
        if installed_vllm_version() != self.vllm_version:
            return False
        ckpt_names = getattr(model, "_ckpt_param_names", None)
        current_ckpt = None if ckpt_names is None else tuple(sorted(ckpt_names))
        if current_ckpt != self.ckpt_name_signature:
            return False
        try:
            self.validate_storage_identity(model)
        except CacheInvalidError:
            return False
        return True

    def validate_storage_identity(self, model: torch.nn.Module) -> None:
        """Validate model identity and storage addresses without reading weights."""
        if id(model) != self.model_id:
            raise CacheInvalidError("The cached LoadPlan belongs to a different model instance.")
        ckpt_names = getattr(model, "_ckpt_param_names", None)
        current_ckpt = None if ckpt_names is None else tuple(sorted(ckpt_names))
        if current_ckpt != self.ckpt_name_signature:
            raise CacheInvalidError("The model checkpoint parameter set changed after planning.")
        for name, snapshot in self.owner_snapshots.items():
            tensor = _get_model_tensor(model, name)
            if tensor is None:
                raise CacheInvalidError(f"Cached target tensor {name!r} is missing from the model.")
            if id(tensor) != snapshot.tensor_id:
                raise CacheInvalidError(f"Cached target tensor {name!r} was replaced after planning.")
            storage = tensor.untyped_storage()
            if int(storage.data_ptr()) != snapshot.storage_ptr or int(storage.nbytes()) != snapshot.storage_nbytes:
                raise CacheInvalidError(f"Storage identity changed for cached target tensor {name!r}.")
        for runtime in self.conversion.runtimes.values():
            if runtime.mode != "receive":
                continue
            snapshot = self.view_snapshots[f"receive:{runtime.key}"]
            current = ViewSnapshot.capture(runtime.unified_tensor)
            if current != snapshot:
                raise CacheInvalidError(f"Receive buffer for canonical key {runtime.key!r} changed after planning.")

    def validate_inside_window(self, model: torch.nn.Module) -> None:
        """Validate cached target layouts after `start_reload` restored them."""
        self.validate_storage_identity(model)
        for name, snapshot in self.owner_snapshots.items():
            tensor = _get_model_tensor(model, name)
            if tensor is None:
                raise CacheInvalidError(f"Cached target tensor {name!r} is missing from the model.")
            current = TensorLayoutSnapshot.capture(name, tensor)
            if current != snapshot:
                raise CacheInvalidError(
                    f"Checkpoint layout changed for cached target tensor {name!r}. "
                    f"Expected {snapshot!r}, got {current!r}."
                )
        for runtime in self.conversion.runtimes.values():
            for index, binding in enumerate(runtime.bindings):
                snapshot = self.view_snapshots[f"target:{runtime.key}:{index}"]
                view = binding.normalized_target_view
                if view is None:
                    view = binding.target_view
                current = ViewSnapshot.capture(view)
                if current != snapshot:
                    raise CacheInvalidError(
                        f"Cached target view for canonical key {runtime.key!r} changed after planning."
                    )
                owner_storages = {
                    snapshot_value.storage_ptr
                    for name, snapshot_value in self.owner_snapshots.items()
                    if name in binding.target_owner_names
                }
                if owner_storages and current.storage_ptr not in owner_storages:
                    raise CacheInvalidError(
                        f"Cached target view for canonical key {runtime.key!r} detached from model storage."
                    )

    def validate_after_wake_up(self, model: torch.nn.Module) -> None:
        """Validate bindings after wake-up while physical pages may have changed."""
        self.validate_storage_identity(model)

    def apply_receive_bindings(self) -> int:
        """Copy received canonical slices into their target model views."""
        copied = 0
        for runtime in self.conversion.runtimes.values():
            if runtime.mode != "receive":
                continue
            receive_tensor = runtime.unified_tensor
            for binding in runtime.bindings:
                assert binding.receive_slices is not None, "receive_slices must be present before copy."
                source = receive_tensor[binding.receive_slices]
                if tuple(source.shape) != tuple(binding.target_view.shape):
                    source = source.reshape(binding.target_view.shape)
                if source.numel() != binding.target_view.numel():
                    raise LoadPlanConversionError(
                        f"Receive copy element count mismatch for {binding.canonical_key!r}: "
                        f"{source.numel()} != {binding.target_view.numel()}."
                    )
                with torch.no_grad():
                    binding.target_view.copy_(source)
                copied += 1
        return copied

    def verify_transfer_shards(
        self,
        transferred_shards: dict[str, set[tuple[int, ...]]],
        local_sharding_dict: dict[str, NIXLSharding] | None = None,
    ) -> None:
        """Require every registered shard of every canonical key to arrive."""
        sharding_dict = local_sharding_dict or self.sharding_dict
        missing_keys: list[str] = []
        missing_shards: list[tuple[str, tuple[int, ...]]] = []
        for key in self.conversion.runtimes:
            registered = sharding_dict.get(key)
            if registered is None:
                missing_keys.append(key)
                continue
            actual = set(transferred_shards.get(key, set()))
            expected = set(registered.shard_indices)
            missing = expected - actual
            if missing:
                missing_shards.extend((key, shard) for shard in sorted(missing))
        if missing_keys or missing_shards:
            raise LoadPlanConversionError(
                f"NIXL pull incomplete: missing_keys={missing_keys[:8]!r}, missing_shards={missing_shards[:8]!r}."
            )

    def readable_precision_state(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Return readable model tensors after the reload window has finished."""
        result: dict[str, torch.Tensor] = {}
        for key, runtime in self.conversion.runtimes.items():
            for name in runtime.target_owner_names:
                tensor = _get_model_tensor(model, name)
                if tensor is not None:
                    result[key] = tensor
                    break
        return result


def validate_direct_reload_target_layout(model: torch.nn.Module) -> None:
    """Reject CPU-padded MoE layers whose runtime layout was not restored by direct reload."""
    mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
    for module_name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        moe_kernel = getattr(quant_method, "moe_kernel", None) if quant_method is not None else None
        fused_experts = getattr(moe_kernel, "fused_experts", None) if moe_kernel is not None else None
        if fused_experts is None or not callable(getattr(fused_experts, "_pad_moe_intermediate", None)):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            ckpt = getattr(param, "_ckpt", None)
            if ckpt is None:
                continue
            ckpt_shape = tuple(int(size) for size in ckpt[1][0])
            ckpt_stride = tuple(int(value) for value in ckpt[1][1])
            runtime_shape = tuple(int(size) for size in param.shape)
            runtime_stride = tuple(int(value) for value in param.stride())
            if runtime_shape != ckpt_shape or runtime_stride != ckpt_stride:
                name = f"{module_name}.{param_name}" if module_name else param_name
                mismatches[name] = (runtime_shape, runtime_stride, ckpt_shape, ckpt_stride)
    if mismatches:
        preview = {name: mismatches[name] for name in sorted(mismatches)[:4]}
        raise UnsupportedLayoutError(
            f"Direct reload cannot safely update CPU-padded MoE parameters {sorted(mismatches)[:4]!r}: "
            f"runtime layout differs from checkpoint layout {preview!r}. "
            "vLLM skips CPU MoE post-load padding on direct reload weight updates. "
            "Use the legacy weight backend for this configuration."
        )


def build_load_plan_state(
    model: torch.nn.Module,
    metadata: Sequence[HfWeightMeta],
    model_info: dict[str, Any],
    *,
    parallel_key: Any,
    tp_rank: int,
    tp_size: int,
    ep_rank: int,
    ep_size: int,
    api,
    model_config,
    device,
    allow_fused_metadata_expansion: bool = True,
) -> LoadPlanState:
    """Build a LoadPlan state inside the required Direct Reload window."""
    if api.direct_reload_active(model):
        raise CacheInvalidError("A Direct Reload window is already active before planning.")
    api.check_plannable(model)
    if not api.reloads_directly(model):
        raise CacheInvalidError(
            "The model did not record a Direct Reload checkpoint layout. "
            "Launch vLLM with VLLM_RELOAD_MODE=direct for the get_dest backend."
        )
    validate_direct_reload_target_layout(model)
    api.start_reload(model)
    try:
        resolution = plan_loads_with_metadata_adapter(
            model,
            metadata,
            model_info,
            api,
            allow_fused_metadata_expansion=allow_fused_metadata_expansion,
        )
        from psrl.utils.converter.vllm_converter import convert_vllm_inplace

        _, _, conversion = convert_vllm_inplace(
            model,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            backend="get_dest",
            tp_size=tp_size,
            ep_size=ep_size,
            hf_metadata=list(resolution.metadata),
            model_info=model_info,
            load_plan=resolution.plan,
            return_conversion=True,
        )
        if conversion is None:
            raise UnsupportedLayoutError("get_dest conversion did not return conversion metadata.")
    except Exception as error:
        try:
            api.finish_reload(model, model_config, device)
        except Exception as finish_error:
            error.add_note(f"Direct Reload window cleanup after planning failed: {finish_error!r}.")
        raise
    state = LoadPlanState(
        model=model,
        metadata=tuple(metadata),
        parallel_key=parallel_key,
        conversion=conversion,
        model_info=model_info,
        source_slices=resolution.source_slices,
        metadata_expanded=resolution.expanded,
        raw_plan_error=resolution.raw_error,
    )
    state.plan_window_open = True
    return state
