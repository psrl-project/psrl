"""Block-scaled FP8 weight transport: quantization plan, scale geometry, and quantization.

A block-scaled weight carries one float32 `_scale_inv` per tile, and vLLM requires every
rank's tiles to be whole. The scale grid therefore shards like its weight and travels as
an ordinary key. Fused parameters whose checkpoint views cut a tile are quantized as one
unit on the rollout rather than per view.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from psrl.utils.nixl import fp8_kernels
from psrl.utils.nixl.moe_grouping import GroupedShards

FP8_DTYPE = torch.float8_e4m3fn
SCALE_SUFFIX = "_scale_inv"
DEFAULT_FP8_BLOCK = (128, 128)


@dataclass(frozen=True)
class QuantizationPlan:
    """Serializable description of the published wire weight format."""

    scheme: str = "none"
    block: tuple[int, int] | None = None
    scale_suffix: str | None = None
    scale_dtype: str | None = None
    weight_dtype: str | None = None

    @property
    def is_quantized(self) -> bool:
        """Whether weights travel with an auxiliary scale parameter."""
        return self.scheme != "none"

    @property
    def weight_torch_dtype(self) -> torch.dtype | None:
        """Resolved torch dtype of the quantized weight, or None when unquantized."""
        return None if self.weight_dtype is None else getattr(torch, self.weight_dtype)

    def scale_key_of(self, weight_key: str) -> str | None:
        """Return the rollout parameter holding `weight_key`'s scale."""
        return None if self.scale_suffix is None else weight_key + self.scale_suffix

    def base_of_scale_key(self, key: str) -> str | None:
        """Return the weight key for a scale key, or None when `key` is not a scale."""
        if self.scale_suffix is None or not key.endswith(self.scale_suffix):
            return None
        return key[: -len(self.scale_suffix)]

    def to_config(self) -> dict[str, Any]:
        """Return a plain dict that survives a Hydra/OmegaConf round trip."""
        return {
            "scheme": self.scheme,
            "block": None if self.block is None else list(self.block),
            "scale_suffix": self.scale_suffix,
            "scale_dtype": self.scale_dtype,
            "weight_dtype": self.weight_dtype,
        }

    @classmethod
    def from_config(cls, raw: Mapping[str, Any] | None) -> QuantizationPlan:
        """Rebuild a resolved plan from `psrl.nixl.publish_quantization`."""
        if not raw:
            return cls()
        values = {key: value for key, value in dict(raw).items() if key in cls.__dataclass_fields__}
        if values.get("block") is not None:
            values["block"] = tuple(int(v) for v in values["block"])
        return cls(**values)


def resolve_quantization_plan(raw: Mapping[str, Any] | None) -> QuantizationPlan:
    """Validate `psrl.nixl.weight_quantization` and resolve its defaults."""
    values = dict(raw or {})
    scheme = str(values.get("scheme") or "none").lower()
    if scheme == "none":
        if values.get("block"):
            raise ValueError("psrl.nixl.weight_quantization.scheme=none does not accept block.")
        return QuantizationPlan()
    if scheme != "fp8":
        raise ValueError(f"Unsupported psrl.nixl.weight_quantization.scheme={scheme!r}. Choose 'none' or 'fp8'.")
    block = tuple(int(v) for v in (values.get("block") or DEFAULT_FP8_BLOCK))
    if len(block) != 2 or block != DEFAULT_FP8_BLOCK:
        raise ValueError(
            f"psrl.nixl.weight_quantization.scheme=fp8 requires block={list(DEFAULT_FP8_BLOCK)}, got {list(block)}."
        )
    return QuantizationPlan(
        scheme="fp8",
        block=block,
        scale_suffix=SCALE_SUFFIX,
        scale_dtype="float32",
        weight_dtype="float8_e4m3fn",
    )


class Fp8BlockQuantizer:
    """Block-FP8 quantizer matching vLLM's serialized `Fp8Config` layout (`_scale_inv`, fp32)."""

    weight_dtype: torch.dtype = FP8_DTYPE
    scale_dtype: torch.dtype = torch.float32

    def __init__(self, plan: QuantizationPlan):
        assert plan.scheme == "fp8" and plan.block is not None, (
            f"Fp8BlockQuantizer requires an fp8 plan with a block size, got {plan!r}."
        )
        self.plan = plan
        self.block: tuple[int, int] = plan.block

    def scale_key_of(self, weight_key: str) -> str:
        """Return the scale key belonging to `weight_key`."""
        scale_key = self.plan.scale_key_of(weight_key)
        assert scale_key is not None, f"Scheme {self.plan.scheme!r} has no scale key."
        return scale_key

    def base_of_scale_key(self, key: str) -> str | None:
        """Return the weight key for a scale key, or None."""
        return self.plan.base_of_scale_key(key)

    def tile_of(self, shard: torch.Tensor, block: tuple[int, int] | None = None) -> tuple[int, ...]:
        """Return the quantization tile across every dimension of `shard`."""
        return (1,) * (shard.dim() - 2) + tuple(self.block if block is None else block)

    def scale_shape(self, shard: torch.Tensor, scale_tile: tuple[int, int] | None = None) -> tuple[int, ...]:
        """Return the scale grid shape for `shard`, optionally on a finer rollout `scale_tile`."""
        return scale_shape(tuple(shard.shape), self.tile_of(shard, scale_tile))

    def validate_weight_shard(self, key: str, shard: torch.Tensor) -> None:
        """Reject a local trainer shard that cuts a quantization tile."""
        if any(size % tile != 0 for size, tile in zip(shard.shape[-2:], self.block)):
            raise ValueError(
                f"{key}: the trainer shard {tuple(shard.shape)} does not hold whole {self.block} "
                "quantization tiles. Adjust the training parallelism or disable FP8."
            )

    def can_quantize_in_place(self, shard: torch.Tensor) -> bool:
        """Whether the fused Triton kernel can write straight into a publish copy."""
        if any(size % tile != 0 for size, tile in zip(shard.shape[-2:], self.block)):
            # Partial tiles require zero-padding before quantization, which the fused kernel omits.
            return False
        return fp8_kernels.available(shard)

    def can_quantize_into(
        self,
        source: torch.Tensor,
        destination: torch.Tensor,
        scale: torch.Tensor,
    ) -> bool:
        """Whether `quantize_into` can address `destination` and `scale` without a copy."""
        if not self.can_quantize_in_place(source):
            return True
        rows = source.numel() // source.shape[-1]
        cols = source.shape[-1]
        try:
            destination.view(rows, cols)
            scale.view(rows // self.block[0], cols // self.block[1])
        except RuntimeError:
            return False
        return True

    def quantize_into(self, source: torch.Tensor, destination: torch.Tensor, scale: torch.Tensor) -> None:
        """Write quantized FP8 bytes and float32 scales for `source` into preallocated buffers."""
        if self.can_quantize_in_place(source):
            fp8_kernels.quantize_into(source, destination, scale, self.block)
            return
        quantized, derived = quantize_blockwise(source, self.tile_of(source))
        destination.copy_(quantized)
        scale.copy_(derived)

    def quantize(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize `source` into newly allocated weight and scale tensors."""
        destination = torch.empty(source.shape, dtype=self.weight_dtype, device=source.device)
        scale = torch.empty(self.scale_shape(source), dtype=self.scale_dtype, device=source.device)
        self.quantize_into(source, destination, scale)
        return destination, scale

    def refine_scale(self, scale: torch.Tensor, repeat: tuple[int, int]) -> torch.Tensor:
        """Repeat a coarse scale over the finer rollout grid it covers."""
        if repeat == (1, 1):
            return scale
        return scale.repeat_interleave(repeat[0], dim=-2).repeat_interleave(repeat[1], dim=-1)


def quantizer_for_plan(plan: QuantizationPlan) -> Fp8BlockQuantizer | None:
    """Build the quantizer for a resolved plan, or None when unquantized."""
    if not plan.is_quantized:
        return None
    if plan.scheme == "fp8":
        return Fp8BlockQuantizer(plan)
    raise ValueError(f"Scheme {plan.scheme!r} has no quantizer.")


def _scale_view_geometry(
    weight_view: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block: tuple[int, int],
) -> tuple[list[int], list[int], int]:
    """Return `(shape, strides, offset)` of `scale` holding the tiles of `weight_view`.

    Each view dim walks one dim of `weight`. A walk in steps of whole tiles keeps its extent
    and steps through scale tiles. A unit-step walk spans whole tiles and shrinks by the tile.
    """
    if not (weight.is_contiguous() and scale.is_contiguous()):
        raise ValueError("Fused weight and scale must be dense.")
    expected = scale_shape(weight.shape, block)
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"Scale {tuple(scale.shape)} is not the {expected} grid of weight {tuple(weight.shape)} at tile {block}."
        )
    offset = (weight_view.data_ptr() - weight.data_ptr()) // weight.element_size()
    origin = []
    for stride in weight.stride():
        origin.append(offset // stride)
        offset %= stride
    if any(o % b for o, b in zip(origin, block)):
        raise ValueError(f"View origin {origin} is not tile aligned to {block}.")
    scale_offset = sum((o // b) * s for o, b, s in zip(origin, block, scale.stride()))

    shape, strides = [], []
    for extent, stride in zip(weight_view.shape, weight_view.stride()):
        if extent == 1:
            shape.append(1)
            strides.append(0)
            continue
        dim = next(d for d, s in enumerate(weight.stride()) if stride % s == 0 and stride // s < weight.shape[d])
        steps = stride // weight.stride(dim)
        if steps % block[dim] == 0:
            shape.append(extent)
            strides.append(steps // block[dim] * scale.stride(dim))
        elif steps == 1 and extent % block[dim] == 0:
            shape.append(extent // block[dim])
            strides.append(scale.stride(dim))
        else:
            raise ValueError(
                f"A walk of {extent} in steps of {steps} along dim {dim} does not cover whole tiles of {block[dim]}."
            )
    return shape, strides, scale_offset


def tile_aligned(
    weight_view: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block: tuple[int, int],
) -> bool:
    """Whether every scale tile of `weight` covers whole elements of `weight_view`."""
    try:
        _scale_view_geometry(weight_view, weight, scale, block)
    except ValueError:
        return False
    return True


def scale_view(
    weight_view: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    block: tuple[int, int],
) -> torch.Tensor:
    """Return the strided view of `scale` holding the tiles of `weight_view`."""
    shape, strides, offset = _scale_view_geometry(weight_view, weight, scale, block)
    return torch.as_strided(scale, shape, strides, offset)


def block_scales_of(
    state_dict: dict,
    *,
    scale_suffix: str = SCALE_SUFFIX,
    weight_dtype: torch.dtype = FP8_DTYPE,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return `{scale_key: (weight_key, tile)}` for every quantized weight that has a scale."""
    found = {}
    for key, entry in state_dict.items():
        if not key.endswith(scale_suffix):
            continue
        base = key[: -len(scale_suffix)]
        if base not in state_dict:
            continue
        base_entry = state_dict[base]
        weight = base_entry.shards[0] if isinstance(base_entry, GroupedShards) else base_entry
        if weight.dtype != weight_dtype:
            continue
        scale = entry.shards[0] if isinstance(entry, GroupedShards) else entry
        tile = tuple(w // s for w, s in zip(weight.shape, scale.shape))
        if isinstance(entry, GroupedShards):
            tile = (1, *tile)
        found[key] = (base, tile)
    return found


def scale_shape(shape, tile) -> tuple[int, ...]:
    """Return the scale grid of `shape`, with a partial tile counting as one entry."""
    return tuple(-(-n // t) for n, t in zip(shape, tile))


def quantize_blockwise(x: torch.Tensor, tile: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `x` to FP8 with one float32 scale per tile, matching vLLM's `per_block_cast_to_fp8`.

    Dimensions not divisible by `tile` are zero-padded so tile amax is unchanged, then cropped back.
    """
    blocks = scale_shape(x.shape, tile)
    shape = tuple(x.shape)
    aligned = tuple(b * t for b, t in zip(blocks, tile))
    if aligned != shape:
        padded = x.new_zeros(aligned)
        padded[tuple(slice(0, n) for n in shape)] = x
        x = padded
    split = [d for pair in zip(blocks, tile) for d in pair]
    tiles = x.reshape(split)
    amax = tiles.abs().float().amax(dim=tuple(range(1, 2 * len(tile), 2)), keepdim=True).clamp(1e-4)
    scale = amax / float(torch.finfo(FP8_DTYPE).max)
    quantized = (tiles * (1.0 / scale)).to(FP8_DTYPE)
    extent = tuple(slice(0, n) for n in shape)
    return quantized.reshape(x.shape)[extent], scale.reshape(blocks)
