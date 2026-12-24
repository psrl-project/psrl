"""Route Megatron checkpoint save and load through the per-rank saver."""

from __future__ import annotations

import logging
from typing import Any

from verl.utils.checkpoint.megatron_checkpoint_manager import MegatronCheckpointManager

from psrl.utils.checkpoint.megatron_saver import (
    load_megatron_checkpoint,
    save_megatron_checkpoint,
)

logger = logging.getLogger(__name__)


class PSRL_PerRankMegatronCheckpointManager(MegatronCheckpointManager):
    """Write and read per-rank checkpoints without Megatron dist_checkpointing."""

    def _save_dist_checkpoint(self, dist_checkpoint_path: str, state_dict: dict) -> None:
        """Write `state_dict` as one file per rank."""
        save_megatron_checkpoint(
            sharded_state_dict=state_dict,
            ckpt_path=dist_checkpoint_path,
            async_save=False,
        )
        logger.info("Saved per-rank Megatron checkpoint to %s.", dist_checkpoint_path)
        return None

    def load_checkpoint(self, *args: Any, **kwargs: Any):
        """Run verl's load with `load_dist_checkpointing` redirected to the per-rank reader."""
        import verl.utils.checkpoint.megatron_checkpoint_manager as verl_manager

        original = verl_manager.load_dist_checkpointing
        verl_manager.load_dist_checkpointing = lambda sharded_state_dict, ckpt_dir, **_kw: load_megatron_checkpoint(
            sharded_state_dict=sharded_state_dict,
            ckpt_dir=ckpt_dir,
        )
        try:
            return super().load_checkpoint(*args, **kwargs)
        finally:
            verl_manager.load_dist_checkpointing = original
