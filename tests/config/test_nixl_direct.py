"""Resolve direct-supply publish dtypes and the write gate."""

import pytest
from omegaconf import OmegaConf
from psrl.utils.config.validation import resolve_direct_supply_config, resolve_train_model_dtype

pytestmark = pytest.mark.cpu_test


def _config(*, ps_mode="nixl_direct", strategy="megatron", rollout_dtype="bfloat16", await_write_gate="auto"):
    return OmegaConf.create(
        {
            "psrl": {
                "ps_mode": ps_mode,
                "nixl": {
                    "publish_train_dtype": None,
                    "publish_rollout_dtype": None,
                    "await_write_gate": await_write_gate,
                },
            },
            "train_actor_rollout_ref": {"actor": {"strategy": strategy, "engine": {}}},
            "gen_actor_rollout_ref": {"rollout": {"dtype": rollout_dtype}},
        }
    )


def test_megatron_train_dtype_is_bf16():
    assert resolve_train_model_dtype(_config(strategy="megatron")) == "bf16"


def test_fsdp_train_dtype_defaults_to_fp32():
    assert resolve_train_model_dtype(_config(strategy="fsdp2")) == "fp32"


def test_direct_supply_enables_write_gate_when_dtypes_match():
    config = _config(strategy="megatron", rollout_dtype="bf16")
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.publish_train_dtype == "bf16"
    assert config.psrl.nixl.publish_rollout_dtype == "bf16"
    assert config.psrl.nixl.await_write_gate is True


def test_direct_supply_disables_write_gate_when_fsdp_fp32_meets_bf16_rollout():
    config = _config(strategy="fsdp2", rollout_dtype="bfloat16")
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.publish_train_dtype == "fp32"
    assert config.psrl.nixl.await_write_gate is False


def test_explicit_write_gate_choice_is_preserved():
    config = _config(await_write_gate=False)
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.await_write_gate is False


def test_ps_backed_modes_leave_publish_fields_unresolved():
    config = _config(ps_mode="nixl_cpu")
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.publish_train_dtype is None
    assert config.psrl.nixl.await_write_gate == "auto"


def test_direct_supply_rejects_colocated_validation():
    from psrl.utils.config.validation import validate_direct_supply_constraints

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


def test_direct_supply_allows_fused_validation():
    from psrl.utils.config.validation import validate_direct_supply_constraints

    config = OmegaConf.create(
        {
            "psrl": {
                "ps_mode": "nixl_direct",
                "colocate_validate_and_train": False,
                "lmcache": {"enable_p2p": False},
            }
        }
    )
    validate_direct_supply_constraints(config)
