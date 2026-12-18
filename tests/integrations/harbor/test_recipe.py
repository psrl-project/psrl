"""Compose the training recipe on a driver without importing the Harbor SDK."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra.utils import instantiate
from omegaconf import OmegaConf
from psrl.trainer.main_ppo import main
from psrl.workers.agent_loop.context import AgentLoopContext
from psrl.workers.agent_loop.loops.utils import DictConfigWrap, get_agent_loop_config
from psrl.workers.config.reward_model import resolve_active_loops
from psrl.workers.reward.reward_loop.registry import get_reward_loop_cls, load_reward_loop

pytestmark = pytest.mark.cpu_test


def _compose(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["main_ppo", "--cfg", "job", *args])
    main()
    return OmegaConf.create(capsys.readouterr().out)


def test_base_recipe_does_not_require_harbor(monkeypatch, capsys):
    monkeypatch.delenv("HARBOR_TASK_ROOT", raising=False)
    monkeypatch.delenv("HARBOR_WORKER_PYTHON", raising=False)
    config = _compose(monkeypatch, capsys)
    assert "harbor" not in config and "harbor" not in config.reward.reward_loops, "Load Harbor only on request."
    assert not {"harbor", "worker_python"}.intersection(config.psrl.agentic_rl), "Keep agentic settings generic."
    assert config.gen_actor_rollout_ref.rollout.agent.worker_python is None, "Use the default agent interpreter."
    assert config.reward.reward_loop_worker.worker_python is None, "Use the default training interpreter."
    assert config.reward.validation_reward_loop_worker.worker_python is None, "Use the default validation interpreter."


def test_terminal_bench_evaluates_without_a_training_file(recipe, monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("TRAIN_FILE")
    config_dir = Path(__file__).resolve().parents[3] / "examples/harbor/config"
    config = _compose(monkeypatch, capsys, "--config-dir", str(config_dir), "--config-name", "terminal_bench")
    OmegaConf.resolve(config)
    assert config.trainer.val_only and config.trainer.val_before_train, "Run one validation pass."
    assert config.trainer.resume_mode == "disable", "Use the selected model without loading an unrelated checkpoint."
    assert config.data.train_files is None and not config.data.train_datas, "Keep tasks out of the training split."
    assert config.data.val_files == str(tmp_path / "val.parquet"), "Use the validation input."
    assert config.gen_actor_rollout_ref.rollout.agent.default_agent_loop == "harbor_agent", "Run the Harbor agent."
    assert config.train_actor_rollout_ref.rollout.val_kwargs.n == 1, "Grade one attempt per task."
    (grading,) = resolve_active_loops(config.reward)
    assert grading.reward_kwargs.binary_reward, "Use binary verifier scores for validation accuracy."


@pytest.fixture
def recipe(monkeypatch, tmp_path, capsys):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("PSRL_PATH", str(root))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("HF_MODEL_PATH", str(tmp_path / "model"))
    monkeypatch.setenv("HARBOR_TASK_ROOT", str(tmp_path))
    monkeypatch.setenv("HARBOR_WORKER_PYTHON", str(tmp_path / "worker" / "bin" / "python"))
    monkeypatch.setenv("PSRL_P3B_ENDPOINT", "unix://sandbox.sock")
    monkeypatch.setenv("TRAIN_FILE", str(tmp_path / "train.parquet"))
    monkeypatch.setenv("VAL_FILE", str(tmp_path / "val.parquet"))
    monkeypatch.setenv("LOCAL_IP", "localhost")
    return _compose(
        monkeypatch, capsys, "--config-dir", str(root / "examples/harbor/config"), "--config-name", "harbor_grpo"
    )


def test_harbor_grpo_recipe(recipe, tmp_path):
    config = recipe
    rollout = config.gen_actor_rollout_ref.rollout
    (agent,) = OmegaConf.load(rollout.agent.agent_loop_config_path)
    assert agent.name == rollout.agent.default_agent_loop, "The recipe must select the configured agent."
    assert agent._target_ == get_agent_loop_config(agent.name)["_target_"], "Use the registered Harbor implementation."
    assert agent.runtime == {"default_agent_timeout_s": 900, "sandbox_grace_s": 600, "max_tokens_per_turn": 4096}, (
        "Load only the agent budgets from the agent configuration."
    )
    assert rollout.multi_turn.enable and rollout.multi_turn.max_turns > 1, "Allow completion confirmation."
    assert rollout.agent.sandbox.adapter.endswith(".P3bAdapter"), "Use the P3B configuration group."
    assert rollout.agent.sandbox.options.endpoint == "unix://sandbox.sock", "Resolve the sandbox endpoint."

    (spec,) = config.data.reward_model_dicts
    assert config.reward.active_loops == [spec.reward_loop_type], "Activate the reward selected by the dataset."
    grading = config.reward.reward_loops[spec.reward_loop_type]
    assert get_reward_loop_cls(grading.reward_loop.name).__name__ == "HarborRewardLoop", "Load the native verifier."
    assert grading.reward_fn[0].name == spec.reward_fn, "Bind the same grading function on both sides."
    assert config.reward.launch_reward_fn_async, "The recipe must exercise the asynchronous handoff."
    assert config.harbor.task_root == grading.reward_kwargs.task_root == str(tmp_path), "Share the task root."
    worker = str(tmp_path / "worker" / "bin" / "python")
    assert rollout.agent.worker_python == worker, "Set the agent interpreter."
    assert config.reward.reward_loop_worker.worker_python == worker, "Set the training reward interpreter."
    assert config.reward.validation_reward_loop_worker.worker_python == worker, "Set the validation interpreter."
    assert config.psrl.agentic_rl.batch_agg_mode == "request", "Keep forks in the same optimizer update."
    assert config.psrl.rollout_gateway.trajectory_id_strategy == "auto", "Enable TITO fork detection."
    assert config.psrl.log_prob.enable_rollout_engine_log_prob, "Capture the policy log probabilities."
    assert config.algorithm.adv_estimator == "grpo" and rollout.n > 1, "Sample a GRPO group."


async def test_recipe_injects_agent_runtime_and_verifier_root(recipe, tmp_path, monkeypatch):
    root = str(tmp_path / "tasks")
    recipe.harbor.task_root = root
    OmegaConf.resolve(recipe)
    monkeypatch.delenv("HARBOR_TASK_ROOT")
    monkeypatch.setattr("psrl.workers.agent_loop.loops.harbor_agent_loop.build_sandbox_factory", Mock())
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1]
    context = AgentLoopContext(
        config=recipe,
        rollout_gateway_url="http://gateway.invalid",
        session_router_url="http://router.invalid",
        reward_manager=Mock(),
        ps_manager_handle=Mock(),
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=object,
        data_config=DictConfigWrap(recipe.data),
    )
    (agent_config,) = OmegaConf.load(recipe.gen_actor_rollout_ref.rollout.agent.agent_loop_config_path)
    agent_config.runtime.max_tokens_per_turn = 123
    agent = instantiate(agent_config, _partial_=True)(context=context)
    (grading,) = resolve_active_loops(recipe.reward)
    verifier = load_reward_loop(recipe, tokenizer, grading.reward_loop, grading.reward_fn[0], **grading.reward_kwargs)
    assert agent.runtime.max_tokens_per_turn == 123, "Hydra must pass the selected agent runtime."
    assert agent.task_root == verifier.task_root == root, "Both workers must use the recipe override."
