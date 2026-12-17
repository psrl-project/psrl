"""
Validate PSRL rollout backends for policy, validation and reward inference.
"""

import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from omegaconf import OmegaConf
from psrl.sandbox.config import DEFAULT_SANDBOX_CONFIG, SandboxConfig
from psrl.workers.config import RolloutConfig
from verl.utils.config import omega_conf_to_dataclass

pytestmark = pytest.mark.cpu_test

_ROLLOUT_CONFIG_PATHS = (
    "gen_actor_rollout_ref.rollout",
    "train_actor_rollout_ref.rollout",
    "reward.reward_loops.gen_qwen3_8b.rollout",
    "reward.reward_loops.gen_skywork.rollout",
)


def test_rollout_defaults_to_vllm():
    assert RolloutConfig().name == "vllm", "PSRL rollout must default to vLLM."


def test_sandbox_overlap_is_opt_in_and_independent_of_the_service():
    config_dir = str(Path(__file__).resolve().parents[2] / "psrl/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=["gen_actor_rollout_ref.rollout.agent.overlap_sandbox_startup=true"],
        )
    assert not RolloutConfig().agent.overlap_sandbox_startup, "The default must wait for the real shell."
    generation = omega_conf_to_dataclass(config.gen_actor_rollout_ref.rollout).agent
    assert generation.overlap_sandbox_startup is True, "The generation agent must honor the override."
    assert config.train_actor_rollout_ref.rollout.agent.overlap_sandbox_startup is False, (
        "The switch must only affect the selected rollout."
    )
    assert "overlap_sandbox_startup" not in generation.sandbox.options, "Service options must remain unchanged."


@pytest.mark.parametrize("name", ["transformers", "transformer", "hf", "sglang", "trtllm"])
def test_unsupported_backend_fails_explicitly(name):
    with pytest.raises(ValueError, match="only the vLLM rollout backend"):
        RolloutConfig(name=name)


@pytest.mark.parametrize("config_path", _ROLLOUT_CONFIG_PATHS)
@pytest.mark.parametrize("backend", ["vllm", "transformers"])
def test_composed_rollout_backend_validation(config_path, backend):
    config_dir = str(Path(__file__).resolve().parents[2] / "psrl/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="ppo_trainer", overrides=[f"{config_path}.name={backend}"])
    rollout = OmegaConf.select(config, config_path)
    if backend == "vllm":
        assert isinstance(omega_conf_to_dataclass(rollout), RolloutConfig), (
            "Every inference role must use the PSRL rollout configuration."
        )
    else:
        with pytest.raises(InstantiationException, match="only the vLLM rollout backend") as error:
            omega_conf_to_dataclass(rollout)
        assert isinstance(error.value.__cause__, ValueError), "Unsupported backends must fail config validation."


def test_vllm_retains_parallelism_validation():
    with pytest.raises(AssertionError, match="expert_parallel_size"):
        RolloutConfig(expert_parallel_size=2, tensor_model_parallel_size=1)


def test_sandbox_group_replaces_all_service_options_without_importing_an_sdk(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "p3b", None)
    monkeypatch.setitem(sys.modules, "psrl.sandbox.backends.p3b", None)
    monkeypatch.setenv("PSRL_P3B_ENDPOINT", "control:9000")
    group = tmp_path / "rollout" / "sandbox"
    group.mkdir(parents=True)
    config = {
        "_target_": "psrl.sandbox.config.SandboxConfig",
        "adapter": "external_service.Adapter",
        "options": {"pool": "alternative"},
    }
    OmegaConf.save(OmegaConf.create(config), group / "alternative.yaml")
    config_dir = str(Path(__file__).resolve().parents[2] / "psrl/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                f"hydra.searchpath=[{tmp_path.as_uri()}]",
                "rollout/sandbox@gen_actor_rollout_ref.rollout.agent.sandbox=alternative",
            ],
        )
    selected = omega_conf_to_dataclass(cfg.gen_actor_rollout_ref.rollout).agent.sandbox
    assert selected == SandboxConfig(adapter="external_service.Adapter", options={"pool": "alternative"}), (
        "Changing the service must replace its full set of options."
    )
    default = cfg.train_actor_rollout_ref.rollout.agent.sandbox
    assert default == OmegaConf.load(DEFAULT_SANDBOX_CONFIG), "Training and scripted checks must share defaults."
    assert default.options.endpoint == "control:9000", "The default service must honor the configured endpoint."
