"""
Isolate the private lookup and transfer queues of vLLM 0.30's Mooncake Store connector.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore


def drain_engine_core(core: EngineCore, config_path: str, timeout: float) -> bool:
    """
    Fence scheduler lookups before requesting the single worker's acknowledgement.
    """
    if not core.is_scheduler_paused() or core.scheduler.has_requests() or core.scheduler.requests:
        raise RuntimeError("Mooncake requires a paused, idle scheduler.")
    if os.environ.get("MOONCAKE_CONFIG_PATH") != config_path:
        raise RuntimeError("EngineCore did not inherit the actor's Mooncake configuration.")

    client = core.scheduler.connector.connector_scheduler.client
    # Discarded requests can leave a running lookup in the serial executor.
    client.executor.submit(lambda: None).result(timeout=timeout)
    if client.futures:
        raise RuntimeError("Mooncake still has pending request lookups.")
    replies = core.model_executor.collective_rpc(
        "psrl_drain_mooncake_worker", args=(config_path, timeout), timeout=timeout
    )
    return len(replies) == 1 and replies[0] is True


def drain_worker(config_path: str, timeout: float) -> bool:
    """
    Wait for both transfer directions before invalidating or releasing GPU blocks.
    """
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import MooncakeStoreConnector

    connector = get_kv_transfer_group()
    if not isinstance(connector, MooncakeStoreConnector) or os.environ.get("MOONCAKE_CONFIG_PATH") != config_path:
        raise RuntimeError("Worker did not initialize the expected Mooncake Store connector.")
    worker = connector.connector_worker
    if worker.lookup_server is None or not worker.lookup_server.thread.is_alive():
        raise RuntimeError("The Mooncake lookup and reset server is unavailable.")
    if not worker.kv_recv_threads or worker.kv_send_thread is None:
        raise RuntimeError("Mooncake transfer threads are missing.")

    deadline = time.monotonic() + timeout
    for thread in (worker.kv_send_thread, *worker.kv_recv_threads):
        while thread.request_queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                raise TimeoutError("Mooncake KV transfers did not drain.")
            time.sleep(0.01)
        if not thread.is_alive():
            raise RuntimeError("A Mooncake transfer thread has exited.")
    return True
