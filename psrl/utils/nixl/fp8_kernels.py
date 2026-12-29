"""Fused in-place block-FP8 quantization kernel.

`block_fp8.quantize_blockwise` reads the input multiple times and allocates FP32
intermediates. Because publish-time quantization is HBM bandwidth bound, this kernel
runs per `(BLOCK_R, BLOCK_C)` tile in two sub-tile passes (`SUB_R x BLOCK_C`): pass 1
streams `amax` into registers while pulling the tile into L1 cache, and pass 2 re-reads
from L1 to scale and store FP8 bytes in place without spilling registers.

Arithmetic matches vLLM's `per_block_cast_to_fp8` bit for bit: float32 `amax` clamped
at `1e-4`, scale computed as `amax * float32(1 / fp8_max)`, and elements multiplied by
the correctly rounded reciprocal (`div_rn`) before casting to `float8e4nv`.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU only environments
    triton = None


if triton is not None:

    @triton.jit
    def _quantize_tiles(
        x_ptr,
        q_ptr,
        s_ptr,
        rows,
        cols,
        stride_xb,
        stride_xr,
        stride_xc,
        stride_qb,
        stride_qr,
        stride_qc,
        stride_sb,
        stride_sr,
        stride_sc,
        inv_fp8_max,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SUB_R: tl.constexpr,
    ):
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        batch_id = tl.program_id(2).to(tl.int64)

        x_base = x_ptr + batch_id * stride_xb
        q_base = q_ptr + batch_id * stride_qb
        s_base = s_ptr + batch_id * stride_sb

        c = tile_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)[None, :]
        c_mask = c < cols

        amax = tl.full((), 1e-4, dtype=tl.float32)
        for row_off in tl.static_range(0, BLOCK_R, SUB_R):
            r = tile_r * BLOCK_R + row_off + tl.arange(0, SUB_R).to(tl.int64)[:, None]
            mask = (r < rows) & c_mask
            x = tl.load(x_base + r * stride_xr + c * stride_xc, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x)))

        scale = amax * inv_fp8_max
        inv = tl.math.div_rn(1.0, scale)

        for row_off in tl.static_range(0, BLOCK_R, SUB_R):
            r = tile_r * BLOCK_R + row_off + tl.arange(0, SUB_R).to(tl.int64)[:, None]
            mask = (r < rows) & c_mask
            x = tl.load(x_base + r * stride_xr + c * stride_xc, mask=mask, other=0.0).to(tl.float32)
            q = (x * inv).to(tl.float8e4nv)
            tl.store(q_base + r * stride_qr + c * stride_qc, q, mask=mask)

        tl.store(s_base + tile_r * stride_sr + tile_c * stride_sc, scale)


# float32(1 / 448), the reciprocal PyTorch multiplies by. Passed as a float32 kernel argument.
_INV_FP8_MAX = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(torch.finfo(torch.float8_e4m3fn).max))


def available(x: torch.Tensor) -> bool:
    """Return whether the Triton block-FP8 kernel can run on `x`."""
    return triton is not None and x.is_cuda and x.dim() >= 2


def _as_3d_views(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    tile: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """View `x`, `q`, `s` as zero-copy `(batch, rows, cols)` tensors, or None if unviewable."""
    if x.dim() < 2 or q.shape != x.shape:
        return None
    block_r, block_c = tile
    if block_r <= 0 or block_c <= 0 or (block_r & (block_r - 1)) or (block_c & (block_c - 1)):
        return None
    rows, cols = x.shape[-2], x.shape[-1]
    s_rows = -(-rows // block_r)
    s_cols = -(-cols // block_c)
    if tuple(s.shape) != (*x.shape[:-2], s_rows, s_cols):
        return None
    if x.dim() == 2:
        return x.unsqueeze(0), q.unsqueeze(0), s.unsqueeze(0)
    if x.dim() == 3:
        return x, q, s
    batch = x.numel() // (rows * cols) if rows and cols else 0
    try:
        return x.view(batch, rows, cols), q.view(batch, rows, cols), s.view(batch, s_rows, s_cols)
    except RuntimeError:
        return None


def quantize_into(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, tile: tuple[int, int]) -> bool:
    """Block-quantize `x` into `q` (FP8) and `s` (fp32 scales) in place.

    Supports partial tiles and arbitrary 2D/3D strided views without intermediate copies.
    Returns True if the Triton kernel ran, or False when the caller should fall back.
    """
    if not available(x) or not (q.is_cuda and s.is_cuda):
        return False
    views = _as_3d_views(x, q, s, tile)
    if views is None:
        return False
    x3, q3, s3 = views
    batch, rows, cols = x3.shape
    if batch == 0 or rows == 0 or cols == 0:
        return True
    block_r, block_c = tile
    sub_r = min(32, block_r)
    grid = (triton.cdiv(rows, block_r), triton.cdiv(cols, block_c), batch)
    _quantize_tiles[grid](
        x3,
        q3,
        s3,
        rows,
        cols,
        x3.stride(0),
        x3.stride(1),
        x3.stride(2),
        q3.stride(0),
        q3.stride(1),
        q3.stride(2),
        s3.stride(0),
        s3.stride(1),
        s3.stride(2),
        _INV_FP8_MAX,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        SUB_R=sub_r,
        num_warps=4,
    )
    return True
