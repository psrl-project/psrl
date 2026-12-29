"""Unit tests for quantized weight transport: plan resolution, block FP8 math, toolchain checks, and config rules."""

from __future__ import annotations

import math

import pytest
import torch
from omegaconf import OmegaConf
from psrl.utils.config.validation import resolve_direct_supply_config
from psrl.utils.cuda_toolchain import DEEP_GEMM_MIN_NVCC, deep_gemm_jit_available, parse_nvcc_version
from psrl.utils.nixl.block_fp8 import (
    FP8_DTYPE,
    block_scales_of,
    quantize_blockwise,
    scale_key_of,
    scale_shape,
    scale_view,
    tile_aligned,
)
from psrl.utils.nixl.nixl_spec import NIXLSharding
from psrl.utils.quantization import (
    QuantizationPlan,
    VllmFp8BlockQuantizer,
    plan_dtype,
    quantizer_for_plan,
    resolve_quantization_plan,
)


def _direct_config(
    *,
    ps_mode: str = "nixl_direct",
    strategy: str = "megatron",
    rollout_dtype: str = "bfloat16",
    scheme: str = "none",
    reader_quantization: bool = False,
    await_write_gate="auto",
    qat_linear: str | None = None,
):
    return OmegaConf.create(
        {
            "psrl": {
                "ps_mode": ps_mode,
                "nixl": {
                    "weight_quantization": {"scheme": scheme, "block": None},
                    "reader_quantization": reader_quantization,
                    "await_write_gate": await_write_gate,
                    "publish_train_dtype": None,
                    "publish_rollout_dtype": None,
                    "publish_quantization": None,
                },
            },
            "train_actor_rollout_ref": {
                "actor": {
                    "strategy": strategy,
                    "engine": {"model_dtype": "bf16"},
                },
                "rollout": {"dtype": rollout_dtype},
            },
            "gen_actor_rollout_ref": {
                "rollout": {
                    "dtype": rollout_dtype,
                    "quantization": {"linear": qat_linear, "moe": None, "config_file": None},
                }
            },
        }
    )


def test_quantization_plan_roundtrip_and_validation() -> None:
    none_plan = resolve_quantization_plan(None)
    assert not none_plan.is_quantized
    assert quantizer_for_plan(none_plan) is None
    assert QuantizationPlan.from_config(none_plan.to_config()) == none_plan

    fp8_plan = resolve_quantization_plan({"scheme": "fp8"})
    assert fp8_plan.is_quantized
    assert fp8_plan.block == (128, 128)
    assert fp8_plan.scale_suffix == "_scale_inv"
    assert plan_dtype(fp8_plan, "weight_dtype") is FP8_DTYPE
    assert plan_dtype(fp8_plan, "scale_dtype") is torch.float32
    assert QuantizationPlan.from_config(fp8_plan.to_config()) == fp8_plan
    assert isinstance(quantizer_for_plan(fp8_plan), VllmFp8BlockQuantizer)

    with pytest.raises(ValueError, match="not implemented"):
        resolve_quantization_plan({"scheme": "mxfp8"})
    with pytest.raises(ValueError, match="Unknown"):
        resolve_quantization_plan({"scheme": "int4"})


def test_block_fp8_quantize_pad_crop_and_scale_views() -> None:
    torch.manual_seed(0)
    # Non-multiple of 128 on rows (64x256, like Qwen3.5 GDN in_proj_ba) uses pad-and-crop semantics.
    w = torch.randn((64, 256), dtype=torch.bfloat16)
    q, s = quantize_blockwise(w, (128, 128))
    assert q.dtype is FP8_DTYPE
    assert s.dtype is torch.float32
    assert tuple(q.shape) == (64, 256)
    assert tuple(s.shape) == (1, 2)
    assert tuple(scale_shape(w.shape, (128, 128))) == (1, 2)

    # Dequantized tiles reconstruct input within FP8 e4m3 dynamic range error.
    expanded = s.repeat_interleave(128, dim=0)[:64].repeat_interleave(128, dim=1)[:, :256]
    recon = q.float() * expanded
    assert torch.allclose(recon, w.float(), atol=0.25, rtol=0.15)

    # Fused weight split along rows: aligned 128-row slice vs sub-tile 64-row slice.
    fused = torch.empty((256, 256), dtype=FP8_DTYPE)
    fused_scale = torch.arange(4, dtype=torch.float32).view(2, 2)
    aligned_view = fused[:128]
    unaligned_view = fused[:64]
    assert tile_aligned(aligned_view, fused, fused_scale, (128, 128))
    assert not tile_aligned(unaligned_view, fused, fused_scale, (128, 128))

    sv = scale_view(aligned_view, fused, fused_scale, (128, 128))
    assert tuple(sv.shape) == (1, 2)
    assert torch.equal(sv, fused_scale[:1])

    state = {"layers.0.proj.weight": fused, scale_key_of("layers.0.proj.weight"): fused_scale}
    scales = block_scales_of(state)
    assert scales[scale_key_of("layers.0.proj.weight")] == ("layers.0.proj.weight", (128, 128))


def test_quantizer_refine_scale() -> None:
    quantizer = VllmFp8BlockQuantizer(resolve_quantization_plan({"scheme": "fp8"}))
    coarse = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    refined = quantizer.refine_scale(coarse, (2, 1))
    assert tuple(refined.shape) == (2, 2)
    assert torch.equal(refined[0], coarse[0])
    assert torch.equal(refined[1], coarse[0])


def test_cuda_toolchain_nvcc_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.9, V12.9.86\n"
    assert parse_nvcc_version(sample) == (12, 9)
    assert parse_nvcc_version("no version here") is None

    monkeypatch.setattr("psrl.utils.cuda_toolchain.nvcc_version", lambda: (12, 8))
    assert not deep_gemm_jit_available()
    monkeypatch.setattr("psrl.utils.cuda_toolchain.nvcc_version", lambda: DEEP_GEMM_MIN_NVCC)
    assert deep_gemm_jit_available()


def test_direct_supply_quantization_config_validation() -> None:
    # Publisher-side FP8 uses separate publish copies -> write gate auto resolves to False.
    cfg_pub = _direct_config(scheme="fp8", reader_quantization=False)
    resolve_direct_supply_config(cfg_pub)
    assert cfg_pub.psrl.nixl.publish_quantization["scheme"] == "fp8"
    assert cfg_pub.psrl.nixl.await_write_gate is False

    # Reader-side FP8 reads live BF16 train shards -> write gate auto resolves to True.
    cfg_reader = _direct_config(scheme="fp8", reader_quantization=True)
    resolve_direct_supply_config(cfg_reader)
    assert cfg_reader.psrl.nixl.reader_quantization is True
    assert cfg_reader.psrl.nixl.await_write_gate is True

    # Reader-side quantization requires scheme=fp8 and megatron.
    with pytest.raises(ValueError, match="scheme=fp8"):
        resolve_direct_supply_config(_direct_config(scheme="none", reader_quantization=True))
    with pytest.raises(ValueError, match="Megatron"):
        resolve_direct_supply_config(_direct_config(scheme="fp8", strategy="fsdp2", reader_quantization=True))

    # Reject mixing veRL QAT rollout.quantization with direct supply.
    with pytest.raises(ValueError, match="trainer-side QAT"):
        resolve_direct_supply_config(_direct_config(qat_linear="fp8"))

    # Reject weight_quantization under PS data plane.
    with pytest.raises(AssertionError, match="direct-supply"):
        resolve_direct_supply_config(_direct_config(ps_mode="nixl_cpu", scheme="fp8"))


def test_nixl_sharding_deepcopy_preserves_quantization_fields() -> None:
    from copy import deepcopy

    sharding = NIXLSharding(
        shard_mesh={0: 2},
        shard_indices=[(0,)],
        scale_tile=(64, 128),
        quant_unit="layers.0.in_proj_ba.weight",
        local_only=True,
    )
    cloned = deepcopy(sharding)
    assert cloned.scale_tile == (64, 128)
    assert cloned.quant_unit == "layers.0.in_proj_ba.weight"
    assert cloned.local_only is True
    assert math.prod(cloned.shard_mesh.values()) == 2
