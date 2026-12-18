"""Verify that the Ray task finalizes its own W&B run before returning."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from psrl.trainer.ppo import ray_trainer

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_tracking_finishes_once_on_return_or_error(monkeypatch, enabled, failed):
    console = Mock()
    wandb = Mock()
    backends = {"console": console}
    if enabled:
        backends["wandb"] = wandb
    tracking = SimpleNamespace(logger=backends)
    monkeypatch.setattr(ray_trainer, "Tracking", Mock(return_value=tracking))
    trainer = object.__new__(ray_trainer.PSRL_RayPPOTrainer)
    trainer.config = OmegaConf.create(
        {"trainer": {"project_name": "test", "experiment_name": "short-run", "logger": list(backends)}}
    )
    trainer._dump_executor = SimpleNamespace(_shutdown=False)

    def train(logger):
        assert logger is tracking, "Use the configured tracking session for this run."
        if enabled:
            logger.logger["wandb"].log(data={"training/global_step": 1}, step=1)
            wandb.finish.assert_not_called()
        if failed:
            raise RuntimeError("training failed")

    trainer._fit_with_tracking = train
    if failed:
        with pytest.raises(RuntimeError, match="training failed"):
            trainer.fit()
    else:
        trainer.fit()

    if enabled:
        wandb.finish.assert_called_once_with(exit_code=int(failed))
    else:
        wandb.finish.assert_not_called()
    assert tracking.logger == {"console": console}, "Leave other backends intact and prevent a second W&B finish."
