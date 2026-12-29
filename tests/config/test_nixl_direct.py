"""Tests for `ps_mode=nixl_direct` config resolution and validation."""

import pytest
from omegaconf import OmegaConf
from psrl.utils.config.validation import resolve_direct_supply_config, validate_direct_supply_constraints

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("ps_mode", "strategy", "rollout_dtype", "await_write_gate", "expected_train", "expected_gate"),
    [
        ("nixl_direct", "megatron", "bf16", "auto", "bf16", True),
        ("nixl_direct", "fsdp2", "bfloat16", "auto", "fp32", False),
        ("nixl_direct", "megatron", "bfloat16", False, "bf16", False),
        ("nixl_cpu", "megatron", "bfloat16", "auto", None, "auto"),
    ],
)
def test_resolve_direct_supply_config(
    ps_mode, strategy, rollout_dtype, await_write_gate, expected_train, expected_gate
):
    config = OmegaConf.create(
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
    resolve_direct_supply_config(config)
    assert config.psrl.nixl.publish_train_dtype == expected_train
    assert config.psrl.nixl.await_write_gate == expected_gate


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
