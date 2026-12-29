"""
Sharding inference for canonical HuggingFace weight slices.

The inference uses only the canonical global shape, the half-open source box in
canonical coordinates, and the TP context. It does not inspect module types,
parameter names, model configuration, or legacy layout plans.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import prod

from psrl.utils.nixl.nixl_spec import NIXLSharding


class ShardingInferenceError(ValueError):
    """Explicit sharding rejection with a stable reason code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class BoxSharding:
    """Inferred sharding for one canonical source box."""

    sharding: NIXLSharding
    shard_mesh: OrderedDict[int, int]
    shard_indices: tuple[tuple[int, ...], ...]
    sharded_dims: tuple[int, ...]
    replica_count: int | None
    local_shape: tuple[int, ...]


def _normalize_shape(shape: tuple[int, ...] | list[int], name: str) -> tuple[int, ...]:
    try:
        result = tuple(int(size) for size in shape)
    except (TypeError, ValueError) as error:
        raise ShardingInferenceError("INVALID_SHAPE", f"{name} is not an integer shape: {error}") from error
    if not result or any(size <= 0 for size in result):
        raise ShardingInferenceError("INVALID_SHAPE", f"{name} must contain positive sizes, got {result!r}.")
    return result


def _normalize_box(box, name: str, rank: int) -> tuple[tuple[int, int], ...]:
    try:
        result = tuple((int(start), int(stop)) for start, stop in box)
    except (TypeError, ValueError) as error:
        raise ShardingInferenceError("INVALID_BOX", f"{name} is not a half-open box: {error}") from error
    if len(result) != rank:
        raise ShardingInferenceError(
            "DIMENSION_MISMATCH",
            f"{name} rank {len(result)} does not match global rank {rank}.",
        )
    return result


def box_extents(box: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    """Return per-dimension lengths of a half-open box."""
    return tuple(stop - start for start, stop in box)


def validate_canonical_box(
    global_shape: tuple[int, ...] | list[int],
    source_box,
    *,
    name: str = "source_box",
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Validate a half-open box against a canonical global shape."""
    shape = _normalize_shape(global_shape, "global_shape")
    box = _normalize_box(source_box, name, len(shape))
    for dim, ((start, stop), global_size) in enumerate(zip(box, shape, strict=True)):
        if start < 0 or stop <= start or stop > global_size:
            raise ShardingInferenceError(
                "BOX_OUT_OF_BOUNDS",
                f"{name} dim {dim} [{start}, {stop}) is outside [0, {global_size}).",
            )
    return shape, box


def infer_sharding_from_box(
    global_shape: tuple[int, ...] | list[int],
    source_box,
    *,
    tp_size: int,
    tp_rank: int,
    allow_multidim: bool = False,
    validate_tp_rank: bool = True,
) -> BoxSharding:
    """
    Infer NIXL sharding from one canonical source box.

    Every sharded axis must divide the global extent evenly and start at a shard
    boundary. The shard count is global extent divided by local extent, and the
    shard index is source start divided by local extent. The resulting index is
    checked against the TP rank and replica layout.

    Args:
        global_shape (tuple[int, ...] | list[int]): Canonical global tensor shape.
        source_box (Sequence[tuple[int, int]]): Half-open source coordinates.
        tp_size (int): Tensor parallel world size.
        tp_rank (int): Tensor parallel rank.
        allow_multidim (bool): Allow multiple sharded dimensions.
        validate_tp_rank (bool): Require the source index to match the TP rank mapping.

    Returns:
        BoxSharding: Inferred sharding metadata and validated local shape.
    """
    shape, box = validate_canonical_box(global_shape, source_box)
    tp_size = int(tp_size)
    tp_rank = int(tp_rank)
    if tp_size <= 0:
        raise ShardingInferenceError("INVALID_TP_SIZE", f"tp_size must be positive, got {tp_size}.")
    if not 0 <= tp_rank < tp_size:
        raise ShardingInferenceError("INVALID_TP_RANK", f"tp_rank {tp_rank} is outside [0, {tp_size}).")

    local_shape = box_extents(box)
    shard_mesh: OrderedDict[int, int] = OrderedDict()
    shard_index_by_dim: dict[int, int] = {}
    for dim, ((start, stop), global_size) in enumerate(zip(box, shape, strict=True)):
        local_size = stop - start
        if local_size == global_size:
            continue
        if global_size % local_size != 0:
            raise ShardingInferenceError(
                "UNEVEN_SHARDING",
                f"global size {global_size} at dim {dim} is not divisible by local size {local_size}.",
            )
        if start % local_size != 0:
            raise ShardingInferenceError(
                "UNALIGNED_BOX",
                f"box start {start} at dim {dim} is not aligned to local size {local_size}.",
            )
        shard_count = global_size // local_size
        shard_index = start // local_size
        if shard_index >= shard_count:
            raise ShardingInferenceError(
                "BOX_OUT_OF_BOUNDS",
                f"shard index {shard_index} at dim {dim} exceeds shard count {shard_count}.",
            )
        shard_mesh[dim] = shard_count
        shard_index_by_dim[dim] = shard_index

    if not shard_mesh:
        sharding = NIXLSharding.default()
        return BoxSharding(
            sharding=sharding,
            shard_mesh=OrderedDict(),
            shard_indices=((0,),),
            sharded_dims=(),
            replica_count=None,
            local_shape=local_shape,
        )

    if len(shard_mesh) > 1 and not allow_multidim:
        raise ShardingInferenceError(
            "MULTIDIM_SHARDING",
            f"base sharding supports one sharded dimension, got mesh {dict(shard_mesh)!r}.",
        )

    total_shards = prod(shard_mesh.values())
    if total_shards > tp_size:
        raise ShardingInferenceError(
            "INCOMPATIBLE_TP",
            f"TP size {tp_size} is smaller than the shard count product {total_shards}.",
        )
    if tp_size % total_shards != 0:
        raise ShardingInferenceError(
            "INCOMPATIBLE_TP",
            f"TP size {tp_size} is not divisible by the shard count product {total_shards}.",
        )
    replica_count = tp_size // total_shards
    indices = tuple(shard_index_by_dim[dim] for dim in shard_mesh)

    if validate_tp_rank and len(shard_mesh) == 1:
        dim = next(iter(shard_mesh))
        expected_index = tp_rank // replica_count
        if indices[0] != expected_index:
            raise ShardingInferenceError(
                "TP_RANK_MISMATCH",
                f"source box shard index {indices[0]} at dim {dim} does not match "
                f"tp_rank={tp_rank} with replica_count={replica_count}.",
            )
    elif validate_tp_rank:
        flat_index = 0
        for index, count in zip(indices, shard_mesh.values(), strict=True):
            if index >= count:
                raise ShardingInferenceError(
                    "BOX_OUT_OF_BOUNDS",
                    f"shard index {index} exceeds shard count {count}.",
                )
            flat_index = flat_index * count + index
        expected_flat = tp_rank // replica_count
        if flat_index != expected_flat:
            raise ShardingInferenceError(
                "TP_RANK_MISMATCH",
                f"source box flat shard index {flat_index} does not match "
                f"tp_rank={tp_rank} with replica_count={replica_count}.",
            )

    sharding = NIXLSharding(
        shard_mesh=OrderedDict((dim, count) for dim, count in shard_mesh.items()),
        shard_indices=[indices],
    )
    return BoxSharding(
        sharding=sharding,
        shard_mesh=sharding.shard_mesh,
        shard_indices=sharding.shard_indices,
        sharded_dims=tuple(shard_mesh.keys()),
        replica_count=replica_count,
        local_shape=local_shape,
    )
