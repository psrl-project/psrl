"""CPU tests for block-FP8 quantization plan and scale-view geometry."""

from __future__ import annotations

import pytest
import torch
from psrl.utils.nixl.block_fp8 import (
    FP8_DTYPE,
    Fp8BlockQuantizer,
    QuantizationPlan,
    block_scales_of,
    quantize_blockwise,
    quantizer_for_plan,
    resolve_quantization_plan,
    scale_view,
    tile_aligned,
)

pytestmark = pytest.mark.cpu_test


def test_quantization_plan_roundtrip_and_rejection() -> None:
    none_plan = resolve_quantization_plan(None)
    assert not none_plan.is_quantized
    assert quantizer_for_plan(none_plan) is None
    assert QuantizationPlan.from_config(none_plan.to_config()) == none_plan

    fp8_plan = resolve_quantization_plan({"scheme": "fp8"})
    assert fp8_plan.is_quantized
    assert fp8_plan.block == (128, 128)
    assert fp8_plan.weight_torch_dtype is FP8_DTYPE
    assert QuantizationPlan.from_config(fp8_plan.to_config()) == fp8_plan
    assert isinstance(quantizer_for_plan(fp8_plan), Fp8BlockQuantizer)

    with pytest.raises(ValueError, match="Unsupported"):
        resolve_quantization_plan({"scheme": "int4"})


def test_block_fp8_quantize_pad_crop_and_scale_views() -> None:
    torch.manual_seed(0)
    # Non-multiple of 128 rows uses pad-and-crop semantics so sub-tile projections match vLLM.
    w = torch.randn((64, 256), dtype=torch.bfloat16)
    q, s = quantize_blockwise(w, (128, 128))
    assert q.dtype is FP8_DTYPE and s.dtype is torch.float32
    assert tuple(q.shape) == (64, 256) and tuple(s.shape) == (1, 2)

    expanded = s.repeat_interleave(128, dim=0)[:64].repeat_interleave(128, dim=1)[:, :256]
    assert torch.allclose(q.float() * expanded, w.float(), atol=0.25, rtol=0.15)

    fused = torch.empty((256, 256), dtype=FP8_DTYPE)
    fused_scale = torch.arange(4, dtype=torch.float32).view(2, 2)
    assert tile_aligned(fused[:128], fused, fused_scale, (128, 128))
    assert not tile_aligned(fused[:64], fused, fused_scale, (128, 128))
    assert torch.equal(scale_view(fused[:128], fused, fused_scale, (128, 128)), fused_scale[:1])

    scales = block_scales_of({"layers.0.proj.weight": fused, "layers.0.proj.weight_scale_inv": fused_scale})
    assert scales == {"layers.0.proj.weight_scale_inv": ("layers.0.proj.weight", (128, 128))}

    # Zero-copy 3D view helper handles 2D/3D strided partial tiles and rejects unviewable 4D.
    from psrl.utils.nixl.fp8_kernels import _as_3d_views

    src3 = torch.empty((4, 64, 256), dtype=torch.bfloat16)[:, :, ::2]
    dst3 = torch.empty((4, 64, 128), dtype=FP8_DTYPE)
    scl3 = torch.empty((4, 1, 1), dtype=torch.float32)
    views = _as_3d_views(src3, dst3, scl3, (128, 128))
    assert views is not None and views[0].data_ptr() == src3.data_ptr() and views[0].shape == (4, 64, 128)

    src4_bad = torch.empty((2, 3, 128, 128), dtype=torch.bfloat16).transpose(0, 1)
    assert (
        _as_3d_views(src4_bad, torch.empty_like(src4_bad, dtype=FP8_DTYPE), torch.empty((3, 2, 1, 1)), (128, 128))
        is None
    )
