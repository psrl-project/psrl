"""Checkpoint schema normalization and generic metadata expansion for LoadPlans."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from psrl.utils.converter.hf_converter import (
    fused_moe_expert_weight_name,
    fused_moe_weight_spec,
)
from psrl.utils.converter.model_mappings import get_fused_moe_expert_prefix
from psrl.utils.converter.plan_errors import DuplicateMetadataError, UnsupportedLayoutError


@dataclass(frozen=True)
class HfWeightMeta:
    """Raw checkpoint metadata in original HF order."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    @property
    def signature(self) -> tuple[str, tuple[int, ...], str]:
        return self.name, self.shape, str(self.dtype)


@dataclass(frozen=True)
class PlanSourceSlice:
    """Mapping from a logical plan key to its source HF checkpoint slice."""

    logical_name: str
    source_name: str
    source_box: tuple[tuple[int, int], ...]
    source_shape: tuple[int, ...]
    source_dtype: torch.dtype


@dataclass(frozen=True)
class ExpandedPlanMetadata:
    """Plan metadata entries and their source checkpoint slices."""

    entries: tuple[tuple[str, tuple[int, ...], torch.dtype], ...]
    source_slices: tuple[PlanSourceSlice, ...]
    expanded: bool


@dataclass(frozen=True)
class LoadPlanResolution:
    """LoadPlan and the metadata schema that produced it."""

    plan: Any
    metadata: tuple[HfWeightMeta, ...]
    source_slices: tuple[PlanSourceSlice, ...]
    expanded: bool
    raw_error: Exception | None


@dataclass(frozen=True)
class CanonicalSegment:
    """One canonical source slice and its matching target view."""

    canonical_key: str
    canonical_global_shape: tuple[int, ...]
    canonical_box: tuple[tuple[int, int], ...]
    target_view: torch.Tensor
    source_box: tuple[tuple[int, int], ...]


def normalize_hf_metadata(metadata: Iterable[Any]) -> tuple[tuple[HfWeightMeta, ...], list[str]]:
    """
    Normalize metadata from PSManager or vLLM ParamMeta objects.

    Args:
        metadata (Iterable[Any]): ParamMeta objects, dicts, or `(name, dtype, shape)` tuples.

    Returns:
        tuple[tuple[HfWeightMeta, ...], list[str]]: Ordered metadata and duplicate names.
    """
    normalized: list[HfWeightMeta] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in metadata:
        name, dtype, shape = _unpack_metadata_item(item)
        if name in seen:
            duplicates.append(name)
            continue
        seen.add(name)
        normalized.append(HfWeightMeta(name=name, shape=tuple(int(x) for x in shape), dtype=dtype))
    return tuple(normalized), duplicates


def _unpack_metadata_item(item: Any) -> tuple[str, torch.dtype, tuple[int, ...]]:
    if hasattr(item, "name") and hasattr(item, "shape") and hasattr(item, "dtype"):
        return str(item.name), _normalize_dtype(item.dtype), tuple(int(x) for x in item.shape)
    if isinstance(item, dict):
        return str(item["name"]), _normalize_dtype(item["dtype"]), tuple(int(x) for x in item["shape"])
    if isinstance(item, (tuple, list)) and len(item) == 3:
        first, second, third = item
        if isinstance(first, str):
            return first, _normalize_dtype(second), tuple(int(x) for x in third)
        raise TypeError(f"Metadata tuple must start with a name, got {first!r}.")
    raise TypeError(f"Unsupported metadata item type {type(item).__name__}.")


def _normalize_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    text = str(value).strip()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    upper = text.upper()
    aliases = {"BF16": "bfloat16", "F16": "float16", "FP16": "float16", "FP32": "float32", "F32": "float32"}
    text = aliases.get(upper, text)
    dtype = getattr(torch, text, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown torch dtype {value!r}.")
    return dtype


def metadata_signature(metadata: Sequence[HfWeightMeta]) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    return tuple(item.signature for item in metadata)


def _identity_source(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> PlanSourceSlice:
    return PlanSourceSlice(
        logical_name=name,
        source_name=name,
        source_box=tuple((0, int(size)) for size in shape),
        source_shape=tuple(int(size) for size in shape),
        source_dtype=dtype,
    )


def expand_fused_moe_metadata(
    metadata: Sequence[HfWeightMeta],
    model_info: dict[str, Any],
) -> ExpandedPlanMetadata:
    """Expand fused MoE metadata using the existing HF converter layout rules."""
    entries: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    sources: list[PlanSourceSlice] = []
    seen: set[str] = set()
    expanded = False
    for item in metadata:
        name = str(item.name)
        shape = tuple(int(size) for size in item.shape)
        dtype = item.dtype
        try:
            spec = fused_moe_weight_spec(name, shape, model_info)
        except ValueError as error:
            raise UnsupportedLayoutError(str(error)) from error
        if spec is None:
            if name in seen:
                raise DuplicateMetadataError(f"Duplicate metadata name {name!r}.")
            seen.add(name)
            entries.append((name, shape, dtype))
            sources.append(_identity_source(name, shape, dtype))
            continue
        expanded = True
        kind = spec["kind"]
        num_experts = int(spec["num_experts"])
        intermediate_size = int(spec["intermediate_size"])
        prefix = str(spec["prefix"])
        if len(shape) != 3:
            raise UnsupportedLayoutError(f"Fused MoE metadata {name!r} must be 3-D, got shape {shape!r}.")
        if kind == "gate_up":
            hidden_size = shape[2]
            if shape[1] != 2 * intermediate_size:
                raise UnsupportedLayoutError(
                    f"Fused gate_up metadata {name!r} has intermediate dim {shape[1]}, "
                    f"expected {2 * intermediate_size}."
                )
            for expert_id in range(num_experts):
                for projection, base in (("gate_proj", 0), ("up_proj", intermediate_size)):
                    logical_name = fused_moe_expert_weight_name(prefix, expert_id, projection)
                    logical_shape = (intermediate_size, hidden_size)
                    if logical_name in seen:
                        raise DuplicateMetadataError(f"Duplicate metadata name {logical_name!r}.")
                    seen.add(logical_name)
                    entries.append((logical_name, logical_shape, dtype))
                    sources.append(
                        PlanSourceSlice(
                            logical_name=logical_name,
                            source_name=name,
                            source_box=(
                                (expert_id, expert_id + 1),
                                (base, base + intermediate_size),
                                (0, hidden_size),
                            ),
                            source_shape=shape,
                            source_dtype=dtype,
                        )
                    )
        else:
            hidden_size = shape[1]
            if shape[2] != intermediate_size:
                raise UnsupportedLayoutError(
                    f"Fused down metadata {name!r} has intermediate dim {shape[2]}, expected {intermediate_size}."
                )
            for expert_id in range(num_experts):
                logical_name = fused_moe_expert_weight_name(prefix, expert_id, "down_proj")
                logical_shape = (hidden_size, intermediate_size)
                if logical_name in seen:
                    raise DuplicateMetadataError(f"Duplicate metadata name {logical_name!r}.")
                seen.add(logical_name)
                entries.append((logical_name, logical_shape, dtype))
                sources.append(
                    PlanSourceSlice(
                        logical_name=logical_name,
                        source_name=name,
                        source_box=(
                            (expert_id, expert_id + 1),
                            (0, hidden_size),
                            (0, intermediate_size),
                        ),
                        source_shape=shape,
                        source_dtype=dtype,
                    )
                )
    return ExpandedPlanMetadata(
        entries=tuple(entries),
        source_slices=tuple(sources),
        expanded=expanded,
    )


def build_plan_metadata_entries(
    metadata: Sequence[HfWeightMeta],
    model_info: dict[str, Any],
) -> tuple[tuple[HfWeightMeta, ...], tuple[PlanSourceSlice, ...], bool]:
    """Expand fused MoE metadata into logical loader entries."""
    expanded = expand_fused_moe_metadata(metadata, model_info)
    plan_metadata = tuple(
        HfWeightMeta(name=name, shape=tuple(shape), dtype=dtype) for name, shape, dtype in expanded.entries
    )
    return plan_metadata, expanded.source_slices, expanded.expanded


def _metadata_has_fused_moe(metadata: Sequence[HfWeightMeta]) -> bool:
    return any(
        get_fused_moe_expert_prefix(item.name, "gate_up_proj") is not None
        or get_fused_moe_expert_prefix(item.name, "down_proj") is not None
        for item in metadata
    )


def _error_mentions_fused_moe(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{type(current).__name__}: {current}"
        if "experts" in text and ("gate_up_proj" in text or "down_proj" in text):
            return True
        current = current.__cause__ or current.__context__
    return False


def _fallback_entry_names(plan: Any) -> list[str]:
    entries = getattr(plan, "entries", None) or {}
    names: list[str] = []
    for name, entry in entries.items():
        if getattr(entry, "writes", None) is None and getattr(entry, "reason", None) is not None:
            names.append(name)
    return names


def plan_fallback_reasons(plan: Any) -> dict[str, str | None]:
    """Return the loader fallback names and reasons carried by a LoadPlan."""
    entries = getattr(plan, "entries", None) or {}
    return {
        name: getattr(entry, "reason", None)
        for name, entry in entries.items()
        if getattr(entry, "writes", None) is None
    }


def _build_param_metas(api, metadata: Sequence[HfWeightMeta]) -> list[Any]:
    return [api.param_meta(item.name, item.dtype, item.shape) for item in metadata]


def plan_loads_with_metadata_adapter(
    model: torch.nn.Module,
    metadata: Sequence[HfWeightMeta],
    model_info: dict[str, Any],
    api,
    *,
    allow_fused_metadata_expansion: bool = True,
) -> LoadPlanResolution:
    """Plan raw metadata, expanding fused MoE entries when raw planning fails or falls back."""
    raw_metas = _build_param_metas(api, metadata)
    try:
        raw_plan = api.plan_loads(model, raw_metas)
    except RuntimeError as raw_error:
        if not allow_fused_metadata_expansion or not _metadata_has_fused_moe(metadata):
            raise
        if not _error_mentions_fused_moe(raw_error):
            raise
        try:
            plan_metadata, source_slices, expanded = build_plan_metadata_entries(metadata, model_info)
        except Exception as expansion_error:
            raw_error.add_note(f"Fused MoE metadata expansion failed: {expansion_error!r}.")
            raise raw_error from expansion_error
        if not expanded:
            raise raw_error
        expanded_metas = _build_param_metas(api, plan_metadata)
        try:
            plan = api.plan_loads(model, expanded_metas)
        except Exception as expanded_error:
            expanded_error.add_note(f"Raw fused metadata plan failed first: {raw_error!r}.")
            raise expanded_error from raw_error
        return LoadPlanResolution(
            plan=plan,
            metadata=plan_metadata,
            source_slices=source_slices,
            expanded=True,
            raw_error=raw_error,
        )

    raw_fallbacks = _fallback_entry_names(raw_plan)
    if not raw_fallbacks or not allow_fused_metadata_expansion or not _metadata_has_fused_moe(metadata):
        return LoadPlanResolution(
            plan=raw_plan,
            metadata=tuple(metadata),
            source_slices=(),
            expanded=False,
            raw_error=None,
        )
    try:
        plan_metadata, source_slices, expanded = build_plan_metadata_entries(metadata, model_info)
    except Exception:
        return LoadPlanResolution(
            plan=raw_plan,
            metadata=tuple(metadata),
            source_slices=(),
            expanded=False,
            raw_error=None,
        )
    if not expanded:
        return LoadPlanResolution(
            plan=raw_plan,
            metadata=tuple(metadata),
            source_slices=(),
            expanded=False,
            raw_error=None,
        )
    expanded_metas = _build_param_metas(api, plan_metadata)
    try:
        expanded_plan = api.plan_loads(model, expanded_metas)
    except Exception:
        return LoadPlanResolution(
            plan=raw_plan,
            metadata=tuple(metadata),
            source_slices=(),
            expanded=False,
            raw_error=None,
        )
    expanded_fallbacks = _fallback_entry_names(expanded_plan)
    if len(expanded_fallbacks) >= len(raw_fallbacks):
        return LoadPlanResolution(
            plan=raw_plan,
            metadata=tuple(metadata),
            source_slices=(),
            expanded=False,
            raw_error=None,
        )
    raw_error = RuntimeError(
        f"Raw plan used load_weights fallback for {len(raw_fallbacks)} key(s): {raw_fallbacks[:4]!r}."
    )
    return LoadPlanResolution(
        plan=expanded_plan,
        metadata=plan_metadata,
        source_slices=source_slices,
        expanded=True,
        raw_error=raw_error,
    )


def build_model_info(
    config: Any, *, fp32_patterns: tuple[str, ...] | None = None
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Extract model info and fp32 patterns without constructing a vLLM layout."""
    from psrl.utils.converter.modeling.hf_modeling import HFParameterMapping

    mapping = HFParameterMapping(config)
    info = dict(mapping.get_model_info())
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is None:
        text_cfg = config
    for key in ("hidden_size", "intermediate_size", "moe_intermediate_size", "num_experts"):
        if key in info:
            continue
        value = text_cfg.get(key) if isinstance(text_cfg, dict) else getattr(text_cfg, key, None)
        if value is not None:
            info[key] = value
    patterns = tuple(fp32_patterns) if fp32_patterns is not None else mapping.get_external_fp32_param_patterns()
    return info, patterns


def is_visual_qkv_name(name: str) -> bool:
    return "visual.blocks" in name and "qkv" in name


def _strided_subview(
    view: torch.Tensor,
    starts: Sequence[int],
    sizes: Sequence[int],
    keep_dims: Sequence[int],
) -> torch.Tensor:
    if (
        tuple(sizes) == tuple(view.shape)
        and tuple(keep_dims) == tuple(range(view.ndim))
        and all(start == 0 for start in starts)
    ):
        return view
    strides = tuple(view.stride(dim) for dim in keep_dims)
    offset = view.storage_offset() + sum(start * view.stride(dim) for dim, start in enumerate(starts))
    subview = torch.as_strided(view, tuple(sizes), strides, offset)
    if subview.untyped_storage().data_ptr() != view.untyped_storage().data_ptr():
        raise UnsupportedLayoutError("Sub-view construction copied target storage.")
    return subview


def _visual_qkv_canonical_geometry(
    meta: HfWeightMeta,
    model_info: dict[str, Any],
) -> tuple[tuple[int, ...], int] | None:
    """Derive the flattened-head canonical shape for a visual block QKV tensor."""
    if not is_visual_qkv_name(meta.name):
        return None
    head_size = model_info.get("vision_head_size")
    if head_size is None:
        raise UnsupportedLayoutError(f"Missing vision_head_size for visual QKV tensor {meta.name!r}.")
    head_size = int(head_size)
    if head_size <= 0:
        raise UnsupportedLayoutError(f"Invalid vision_head_size {head_size} for visual QKV tensor {meta.name!r}.")
    if len(meta.shape) not in (1, 2):
        raise UnsupportedLayoutError(
            f"Visual QKV tensor {meta.name!r} must have rank 1 or 2, got shape {meta.shape!r}."
        )
    rows = int(meta.shape[0])
    if rows % 3 != 0:
        raise UnsupportedLayoutError(f"Visual QKV rows {rows} must be divisible by 3 for {meta.name!r}.")
    if rows % head_size != 0:
        raise UnsupportedLayoutError(
            f"Visual QKV rows {rows} must be divisible by vision_head_size {head_size} for {meta.name!r}."
        )
    if len(meta.shape) == 2 and meta.shape[1] == head_size:
        raise UnsupportedLayoutError(
            f"Visual QKV tensor {meta.name!r} already has flattened head width {head_size}. "
            "This shape is ambiguous for source-box conversion."
        )
    num_heads = rows // head_size
    if len(meta.shape) == 1:
        return (num_heads, head_size, 1), head_size
    return (num_heads, head_size, *meta.shape[1:]), head_size


def _visual_qkv_target_view(dst_view: torch.Tensor, head_size: int) -> torch.Tensor:
    """View a target visual QKV write region in flattened-head coordinates."""
    if dst_view.ndim == 1:
        if dst_view.shape[0] % head_size != 0:
            raise UnsupportedLayoutError(
                f"Visual QKV target rows {dst_view.shape[0]} are not divisible by head size {head_size}."
            )
        shape = (dst_view.shape[0] // head_size, head_size, 1)
        strides = (head_size * dst_view.stride(0), dst_view.stride(0), 1)
    elif dst_view.ndim == 2:
        if dst_view.shape[0] % head_size != 0:
            raise UnsupportedLayoutError(
                f"Visual QKV target rows {dst_view.shape[0]} are not divisible by head size {head_size}."
            )
        shape = (dst_view.shape[0] // head_size, head_size, dst_view.shape[1])
        strides = (head_size * dst_view.stride(0), dst_view.stride(0), dst_view.stride(1))
    else:
        raise UnsupportedLayoutError(
            f"Visual QKV target view must have rank 1 or 2, got shape {tuple(dst_view.shape)!r}."
        )
    view = torch.as_strided(dst_view, shape, strides, dst_view.storage_offset())
    if view.untyped_storage().data_ptr() != dst_view.untyped_storage().data_ptr():
        raise UnsupportedLayoutError("Visual QKV target view construction changed storage.")
    if view.data_ptr() != dst_view.data_ptr() or tuple(view.shape) != shape:
        raise UnsupportedLayoutError("Visual QKV target view construction changed geometry.")
    return view


def _packed_linear_attn_spec(
    param_name: str,
    model_info: dict[str, Any],
) -> list[tuple[str, int]] | None:
    """Return the canonical projection names and sizes for a packed GDN tensor."""
    if "linear_attn.conv1d.weight" in param_name:
        required = (
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
        )
        if not all(key in model_info for key in required):
            raise UnsupportedLayoutError(f"Missing linear attention dims for {param_name!r}.")
        key_dim = model_info["linear_num_key_heads"] * model_info["linear_key_head_dim"]
        value_dim = model_info["linear_num_value_heads"] * model_info["linear_value_head_dim"]
        return [("q", key_dim), ("k", key_dim), ("v", value_dim)]
    if "linear_attn.in_proj_qkv.weight" in param_name:
        if "linear_key_dim" not in model_info or "linear_value_dim" not in model_info:
            raise UnsupportedLayoutError(f"Missing linear attention dims for {param_name!r}.")
        return [
            ("q", model_info["linear_key_dim"]),
            ("k", model_info["linear_key_dim"]),
            ("v", model_info["linear_value_dim"]),
        ]
    return None


def split_canonical_segments(
    meta: HfWeightMeta,
    box: tuple[tuple[int, int], ...],
    dst_view: torch.Tensor,
    model_info: dict[str, Any],
) -> list[CanonicalSegment]:
    """Split one get_dest pair into canonical HF regions."""
    box_shape = tuple(stop - start for start, stop in box)
    if tuple(dst_view.shape) != box_shape:
        raise UnsupportedLayoutError(
            f"Destination view shape {tuple(dst_view.shape)!r} does not match source box extents "
            f"{box_shape!r} for {meta.name!r}."
        )

    visual_qkv = _visual_qkv_canonical_geometry(meta, model_info)
    if visual_qkv is not None:
        canonical_global_shape, head_size = visual_qkv
        if len(box) != len(meta.shape):
            raise UnsupportedLayoutError(
                f"Visual QKV box rank {len(box)} does not match shape rank {len(meta.shape)} for {meta.name!r}."
            )
        row_start, row_stop = box[0]
        if row_start % head_size != 0 or row_stop % head_size != 0:
            raise UnsupportedLayoutError(
                f"Visual QKV source box {box!r} for {meta.name!r} is not aligned to vision head size {head_size}."
            )
        head_start = row_start // head_size
        head_stop = row_stop // head_size
        if len(meta.shape) == 1:
            canonical_box = ((head_start, head_stop), (0, head_size), (0, 1))
        else:
            canonical_box = ((head_start, head_stop), (0, head_size), *box[1:])
        target_view = _visual_qkv_target_view(dst_view, head_size)
        return [
            CanonicalSegment(
                canonical_key=meta.name,
                canonical_global_shape=canonical_global_shape,
                canonical_box=canonical_box,
                target_view=target_view,
                source_box=box,
            )
        ]

    try:
        fused_moe = fused_moe_weight_spec(meta.name, meta.shape, model_info)
    except ValueError as error:
        raise UnsupportedLayoutError(str(error)) from error
    if fused_moe is not None:
        kind = fused_moe["kind"]
        num_experts = fused_moe["num_experts"]
        intermediate_size = fused_moe["intermediate_size"]
        prefix = fused_moe["prefix"]
        if len(box) != 3:
            raise UnsupportedLayoutError(f"Fused MoE source {meta.name!r} must be 3-D, got box rank {len(box)}.")
        segments: list[CanonicalSegment] = []
        expert_start = max(box[0][0], 0)
        expert_stop = min(box[0][1], num_experts)
        for expert_id in range(expert_start, expert_stop):
            expert_rel = expert_id - box[0][0]
            if kind == "gate_up":
                for projection, base in (("gate_proj", 0), ("up_proj", intermediate_size)):
                    row_start = max(box[1][0], base)
                    row_stop = min(box[1][1], base + intermediate_size)
                    if row_start >= row_stop:
                        continue
                    canonical_key = fused_moe_expert_weight_name(prefix, expert_id, projection)
                    canonical_global_shape = (intermediate_size, meta.shape[2])
                    canonical_box = (
                        (row_start - base, row_stop - base),
                        (box[2][0], box[2][1]),
                    )
                    target_view = _strided_subview(
                        dst_view,
                        starts=(expert_rel, row_start - box[1][0], 0),
                        sizes=(row_stop - row_start, box_shape[2]),
                        keep_dims=(1, 2),
                    )
                    segments.append(
                        CanonicalSegment(
                            canonical_key=canonical_key,
                            canonical_global_shape=canonical_global_shape,
                            canonical_box=canonical_box,
                            target_view=target_view,
                            source_box=box,
                        )
                    )
            else:
                canonical_key = fused_moe_expert_weight_name(prefix, expert_id, "down_proj")
                canonical_global_shape = (meta.shape[1], intermediate_size)
                canonical_box = ((box[1][0], box[1][1]), (box[2][0], box[2][1]))
                target_view = _strided_subview(
                    dst_view,
                    starts=(expert_rel, 0, 0),
                    sizes=(box_shape[1], box_shape[2]),
                    keep_dims=(1, 2),
                )
                segments.append(
                    CanonicalSegment(
                        canonical_key=canonical_key,
                        canonical_global_shape=canonical_global_shape,
                        canonical_box=canonical_box,
                        target_view=target_view,
                        source_box=box,
                    )
                )
        if not segments:
            raise UnsupportedLayoutError(
                f"Fused MoE box {box!r} for {meta.name!r} does not cover any local canonical region."
            )
        return segments

    packed = _packed_linear_attn_spec(meta.name, model_info)
    if packed is not None:
        if len(box) != len(meta.shape):
            raise UnsupportedLayoutError(f"Box rank does not match shape rank for {meta.name!r}.")
        segments = []
        inner_dim_start = box[0][0]
        inner_dim_stop = box[0][1]
        offset = 0
        for suffix, size in packed:
            segment_start = offset
            segment_stop = offset + size
            offset = segment_stop
            row_start = max(inner_dim_start, segment_start)
            row_stop = min(inner_dim_stop, segment_stop)
            if row_start >= row_stop:
                continue
            canonical_key = f"{meta.name}_{suffix}"
            canonical_global_shape = (size, *meta.shape[1:])
            canonical_box = (
                (row_start - segment_start, row_stop - segment_start),
                *box[1:],
            )
            starts = [row_start - box[0][0], *[dim_box[0] for dim_box in box[1:]]]
            sizes = [row_stop - row_start, *[dim_box[1] - dim_box[0] for dim_box in box[1:]]]
            keep_dims = list(range(dst_view.ndim))
            target_view = _strided_subview(dst_view, starts=starts, sizes=sizes, keep_dims=keep_dims)
            segments.append(
                CanonicalSegment(
                    canonical_key=canonical_key,
                    canonical_global_shape=canonical_global_shape,
                    canonical_box=canonical_box,
                    target_view=target_view,
                    source_box=box,
                )
            )
        return segments

    return [
        CanonicalSegment(
            canonical_key=meta.name,
            canonical_global_shape=meta.shape,
            canonical_box=box,
            target_view=dst_view,
            source_box=box,
        )
    ]
