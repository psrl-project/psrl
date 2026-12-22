"""
Define training step strategies and stage metadata.

`STAGE_META` distinguishes chunk-safe, batch-coupled, and optimizer stages.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import transfer_queue as tq
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.debug import marked_timer

from psrl.trainer.ppo.utils import graded_ratio
from psrl.utils.logger import EventType, log_dual_events

if TYPE_CHECKING:
    from psrl.trainer.ppo.ray_trainer import PSRL_RayPPOTrainer

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

STAGE_META: dict[str, str] = {
    "old_log_prob": "per_sample",
    "ref_log_prob": "per_sample",
    "values": "per_sample",
    "reward": "per_sample",
    "advantage": "batch_coupled",
    "update_actor": "optimizer_step",
    "update_critic": "optimizer_step",
}


class StepStrategy(ABC):
    """Base class for training step orchestration.

    `run_step(buffer_id, metrics, timing_raw)` is the single entry point.
    Each strategy acquires the batch, pipelines the phase methods, and
    returns the final full `KVBatchMeta`.

    The trainer reference gives access to all phase methods and config
    without copying state.
    """

    def __init__(self, trainer: PSRL_RayPPOTrainer) -> None:
        self.trainer = trainer

    @abstractmethod
    def run_step(self, buffer_id: int, metrics: dict, timing_raw: dict):
        """Execute all training phases for one step.

        Args:
            buffer_id: Training buffer slot index (``global_steps - 1``).
            metrics: Accumulator dict updated in-place by phase methods.
            timing_raw: Timing dict for ``marked_timer`` instrumentation.

        Returns:
            KVBatchMeta: The final full batch (used for metrics and cleanup).
        """

    def maybe_collect_pmr(self, batch, metrics: dict, timing_raw: dict) -> None:
        """Collect global-batch Prefix Match Rate metrics when enabled."""
        if not self.trainer.config.trainer.get("enable_pmr_analysis", False):
            return
        with marked_timer("pmr", timing_raw, color="magenta"):
            self.trainer.collect_prefix_match_rate(batch, metrics)

    def should_skip_low_graded_ratio(self, batch, metrics: dict) -> bool:
        """Return True when the batch's graded ratio falls below `algorithm.min_graded_ratio`."""
        t = self.trainer
        min_graded_ratio = float(t.config.algorithm.get("min_graded_ratio", 0.0) or 0.0)
        if min_graded_ratio <= 0:
            return False
        real_keys = [key for key, tag in zip(batch.keys, batch.tags) if not tag.get("is_padding", False)]
        if not real_keys:
            return False
        reason_data = tq.kv_batch_get(
            keys=real_keys,
            partition_id=batch.partition_id,
            select_fields=["terminate_reason"],
        )
        reasons = [str(value) for value in tu.get(reason_data, "terminate_reason")]
        ratio = graded_ratio(reasons)
        metrics["episode/graded_ratio"] = ratio
        if ratio < min_graded_ratio:
            metrics["episode/skipped_low_graded_ratio"] = 1.0
            psrl_logger.warning(
                f"Skipping the actor update at step {t.global_steps}: graded ratio {ratio:.3f} "
                f"is below the {min_graded_ratio:.3f} gate."
            )
            return True
        return False

    def _run_ckpt_and_validate(
        self,
        batch,
        metrics: dict,
        timing_raw: dict,
        actor_updated: bool = True,
    ) -> None:
        """Shared checkpoint, rollout dump, and validation tail.

        Args:
            batch: Final full batch after all training phases.
            metrics: Accumulator dict updated with validation metrics.
            timing_raw: Timing dict passed to ``marked_timer`` contexts.
            actor_updated: Whether the actor was updated this step.
                Checkpoint save is gated on this flag to match the original
                ``ray_trainer.fit()`` behavior where saving only happened
                after the actor update. Rollout dump and validation run
                regardless.
        """
        t = self.trainer
        is_last_step = t.global_steps == t.total_training_steps
        esi_close = should_save_ckpt_esi(
            max_steps_duration=t.max_steps_duration,
            redundant_time=t.config.trainer.esi_redundant_time,
        )
        if (
            actor_updated
            and t.config.trainer.save_freq > 0
            and (is_last_step or t.global_steps % t.config.trainer.save_freq == 0 or esi_close)
        ):
            if esi_close:
                print("Force saving checkpoint: ESI instance expiration approaching.")
            with marked_timer("save_checkpoint", timing_raw, color="green"):
                with log_dual_events(
                    "Save checkpoint",
                    psrl_logger,
                    event_type=EventType.OTHER,
                ):
                    t._save_checkpoint()

        rollout_data_dir = t.config.trainer.get("rollout_data_dir", None)
        if rollout_data_dir:
            t._log_rollout_data(batch, timing_raw, rollout_data_dir)

        if t.config.trainer.test_freq > 0 and (is_last_step or t.global_steps % t.config.trainer.test_freq == 0):
            with marked_timer("testing", timing_raw, color="green"):
                with log_dual_events("Validate", psrl_logger, event_type=EventType.VAL):
                    val_metrics: dict = t._validate()
                    if is_last_step:
                        t._last_val_metrics = val_metrics
            metrics.update(val_metrics)


def build_step_strategy(cfg, trainer: PSRL_RayPPOTrainer) -> StepStrategy:
    """Return the appropriate ``StepStrategy`` based on ``psrl.fine_grain_overlap``."""
    if cfg is None or str(getattr(cfg, "granularity", "none")) == "none":
        from psrl.trainer.ppo.strategies.full_batch import FullBatchStepStrategy

        return FullBatchStepStrategy(trainer)

    from psrl.trainer.ppo.strategies.fine_grain_overlap import FineGrainOverlapStrategy

    return FineGrainOverlapStrategy(trainer, cfg)
