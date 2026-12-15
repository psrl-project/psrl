import logging
import os
from contextlib import AbstractContextManager, nullcontext

from vllm.v1.worker.gpu_worker import Worker

from vllm_patches.core import min_vllm_version, vLLMPatch

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

_ORIGINAL_WORKER_LOAD_MODEL = Worker.load_model


@min_vllm_version("0.30.0")
class TMSMemoryPoolPatch(vLLMPatch[Worker]):
    """Route vLLM's sleep-mode allocations through torch_memory_saver.

    Only the allocation-scope hook and weight-arena finalization are replaced.
    Suspend/resume is owned by ``vllm_patches.backends.tms.TMSBackend`` (selected
    with ``ModelConfig.sleep_mode_backend = "tms"``).
    """

    def load_model(self, *args, **kwargs) -> None:
        _ORIGINAL_WORKER_LOAD_MODEL(self, *args, **kwargs)
        from vllm_patches.patches.weight_arena import finalize_pending_weight_arena

        finalize_pending_weight_arena(self.model_runner)

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        """Get the memory pool context manager if sleep mode is enabled."""
        if not self.vllm_config.model_config.enable_sleep_mode:
            return nullcontext()

        from torch_memory_saver import torch_memory_saver

        enable_weights_cpu_backup = self.vllm_config.additional_config.get("enable_weights_cpu_backup", False)
        return torch_memory_saver.region(
            tag=tag,
            enable_cpu_backup=enable_weights_cpu_backup,
        )
