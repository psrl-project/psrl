"""Tests for `ps_mode=nixl_direct` config resolution and validation."""

import pytest
from omegaconf import OmegaConf
from psrl.utils.config.validation import resolve_direct_supply_config, validate_direct_supply_constraints

pytestmark = pytest.mark.cpu_test


def _direct_config(
    *,
    ps_mode="nixl_direct",
    strategy="megatron",
    rollout_dtype="bfloat16",
    scheme="none",
    reader_quantization=False,
    await_write_gate="auto",
    qat_linear=None,
):
    return OmegaConf.create(
        {
            "psrl": {
                "ps_mode": ps_mode,
                "nixl": {
                    "weight_quantization": {"scheme": scheme, "block": None},
                    "reader_quantization": reader_quantization,
                    "publish_train_dtype": None,
                    "publish_rollout_dtype": None,
                    "publish_quantization": None,
                    "await_write_gate": await_write_gate,
                },
            },
            "train_actor_rollout_ref": {"actor": {"strategy": strategy, "engine": {}}},
            "gen_actor_rollout_ref": {
                "rollout": {
                    "dtype": rollout_dtype,
                    "quantization": {"linear": qat_linear, "moe": None, "config_file": None},
                }
            },
        }
    )


@pytest.mark.parametrize(
    (
        "ps_mode",
        "strategy",
        "rollout_dtype",
        "scheme",
        "reader_quantization",
        "await_write_gate",
        "expected_train",
        "expected_gate",
    ),
    [
        ("nixl_direct", "megatron", "bf16", "none", False, "auto", "bf16", True),
        ("nixl_direct", "fsdp2", "bfloat16", "none", False, "auto", "fp32", False),
        ("nixl_direct", "megatron", "bfloat16", "none", False, False, "bf16", False),
        ("nixl_direct", "megatron", "bfloat16", "fp8", False, "auto", "bf16", False),
        ("nixl_direct", "megatron", "bfloat16", "fp8", True, "auto", "bf16", True),
        ("nixl_cpu", "megatron", "bfloat16", "none", False, "auto", None, "auto"),
    ],
)
def test_resolve_direct_supply_config(
    ps_mode,
    strategy,
    rollout_dtype,
    scheme,
    reader_quantization,
    await_write_gate,
    expected_train,
    expected_gate,
):
    config = _direct_config(
        ps_mode=ps_mode,
        strategy=strategy,
        rollout_dtype=rollout_dtype,
        scheme=scheme,
        reader_quantization=reader_quantization,
        await_write_gate=await_write_gate,
    )
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.publish_train_dtype == expected_train
    assert config.psrl.nixl.await_write_gate == expected_gate


def test_direct_supply_quantization_rejects_invalid_combinations():
    with pytest.raises(ValueError, match="scheme=fp8"):
        resolve_direct_supply_config(_direct_config(scheme="none", reader_quantization=True))
    with pytest.raises(ValueError, match="Megatron"):
        resolve_direct_supply_config(_direct_config(scheme="fp8", strategy="fsdp2", reader_quantization=True))
    with pytest.raises(ValueError, match="trainer-side QAT"):
        resolve_direct_supply_config(_direct_config(qat_linear="fp8"))
    with pytest.raises(AssertionError, match="direct-supply"):
        resolve_direct_supply_config(_direct_config(ps_mode="nixl_cpu", scheme="fp8"))


def test_validate_direct_supply_constraints():
    config = OmegaConf.create(
        {
            "psrl": {
                "ps_mode": "nixl_direct",
                "colocate_validate_and_train": True,
                "lmcache": {"enable_p2p": False},
            }
        }
    )
    with pytest.raises(AssertionError, match="colocate_validate_and_train=False"):
        validate_direct_supply_constraints(config)

    config.psrl.colocate_validate_and_train = False
    validate_direct_supply_constraints(config)
