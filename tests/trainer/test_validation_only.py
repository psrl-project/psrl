"""Check that isolated evaluation never needs a training split or a training step."""

from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from psrl.trainer.ppo import ray_trainer
from psrl.utils.dataset import data_processor

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("val_only", [False, True])
def test_dataloaders_resolve_only_the_requested_splits(monkeypatch, val_only):
    cls = data_processor.DataProcessor.__ray_metadata__.modified_class
    processor = object.__new__(cls)
    processor.config = OmegaConf.create(
        {
            "trainer": {"val_only": val_only, "total_epochs": 2, "total_training_steps": 3},
            "data": {
                "train_files": None if val_only else "training.parquet",
                "val_files": "validation.parquet",
                "train_batch_size": 2,
                "val_batch_size": 3,
                "dataloader_num_workers": 0,
                "validation_shuffle": False,
            },
            "psrl": {"rollout_coordination": {"redundant_rollout": {"enable": False}}},
        }
    )
    processor.tokenizer = processor.processor = None
    processor._dataset_config = lambda spec: spec
    dataset = Mock()
    dataset.__len__ = Mock(return_value=5)
    create = Mock(return_value=[dataset])
    monkeypatch.setattr(data_processor, "create_multi_rl_datasets", create)
    monkeypatch.setattr(data_processor, "create_rl_sampler", lambda *args: range(5))

    processor._create_dataloader()

    files = [call.args[0][0].file for call in create.call_args_list]
    assert processor.get_val_batch_num() == 2, "Include the final partial validation batch."
    if val_only:
        assert files == ["validation.parquet"], "Do not open training data for validation."
        assert processor.get_total_training_steps() == 0, "No optimizer updates are scheduled."
        dataset.over_sample_dataset.assert_not_called()
    else:
        assert files == ["training.parquet", "validation.parquet"], "Load both splits for training."
        assert processor.get_total_training_steps() == 3, "Respect the configured cap on training steps."


def test_validation_only_runs_once_after_resume_without_training(monkeypatch, tmp_path):
    checkpoint = tmp_path / "global_step_17"
    checkpoint.mkdir()
    (checkpoint / "data.pt").touch()
    trainer = Mock()
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "val_only": True,
                "val_before_train": False,
                "default_hdfs_dir": None,
                "default_local_dir": str(tmp_path),
                "resume_mode": "resume_path",
                "resume_from_path": str(checkpoint),
                "project_name": "validation",
                "experiment_name": "validation",
            }
        }
    )
    trainer._actor_resume_loaded = True
    trainer.use_critic = False
    trainer._load_checkpoint.side_effect = lambda: ray_trainer.PSRL_RayPPOTrainer._load_checkpoint(trainer)
    trainer.total_training_steps = 0
    trainer.agent_loop_workers = trainer.reward_loop_workers = trainer.validation_reward_loop_workers = []
    trainer._validate.return_value = {"accuracy": 1.0}
    monkeypatch.setattr(ray_trainer.ray, "get", Mock())
    logger = Mock()

    ray_trainer.PSRL_RayPPOTrainer._fit_with_tracking(trainer, logger)

    trainer.data_processor.load_train_dataloader.remote.assert_not_called()
    trainer._validate.assert_called_once_with()
    logger.log.assert_called_once_with(data={"accuracy": 1.0}, step=17)
    trainer.start_data_processor.assert_not_called()
    trainer._shutdown_dump_executor.assert_called_once_with()
