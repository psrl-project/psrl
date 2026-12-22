"""SMG engine servicer that adds the LMCache off-GPU tier to KV events.

The router's cache-aware policy scores GPU-resident blocks and off-GPU blocks
through one positional index, fed by the servicer's `SubscribeKvEvents` stream.
vLLM reports only its own blocks, so this servicer merges the node's LMCache
event stream into the same gRPC stream, rewriting sequence numbers so the two
sources form one monotonically increasing sequence (the router drops any batch
whose number is not greater than the last one it saw).

LMCache events are emitted once per node, on data-parallel rank 0, because the
node's MP server owns the KV of every local rank.
"""

from __future__ import annotations

import asyncio
import logging

from smg_grpc_servicer.vllm.servicer import VllmEngineServicer

import grpc
from psrl.utils.kv_cache import KVCacheManager
from psrl.workers.gen.lmcache_kv_events import LMCacheKvEventBridge

psrl_logger = logging.getLogger(__file__)

# Bounded so a slow router applies backpressure to the converters instead of
# growing an unbounded queue.
_QUEUE_SIZE = 256


class _MetadataGate:
    """Context proxy that records when the wrapped generator sent metadata.

    The vLLM event generator sends initial metadata itself. The LMCache
    producer must not produce a batch before that call, or gRPC would send
    metadata implicitly and the later explicit call would fail.
    """

    def __init__(self, context, sent: asyncio.Event) -> None:
        self._context = context
        self._sent = sent

    async def send_initial_metadata(self, metadata) -> None:
        self._sent.set()
        await self._context.send_initial_metadata(metadata)

    def __getattr__(self, name):
        return getattr(self._context, name)


class _VersionedEngine:
    """Apply the LMCache tag at SMG's admitted request boundary."""

    def __init__(self, engine, manager: KVCacheManager) -> None:
        self._engine = engine
        self._manager = manager

    async def add_request(self, *, params, **kwargs):
        # SMG builds sampling parameters before waiting for a paused engine to finish loading weights.
        self._manager.tag_request(params)
        return await self._engine.add_request(params=params, **kwargs)

    def __getattr__(self, name):
        return getattr(self._engine, name)


class PSRLVllmEngineServicer(VllmEngineServicer):
    """`VllmEngineServicer` that also forwards the node's LMCache events."""

    def __init__(
        self,
        *args,
        cache_aware: bool = False,
        lmcache_bridge: LMCacheKvEventBridge | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        self._lmcache_bridge = lmcache_bridge
        if manager is None or not manager.enabled:
            return
        if manager.config.multi_version_kv:
            self.engine = _VersionedEngine(self.engine, manager)
        if lmcache_bridge is None and cache_aware and manager.config.enable_kv_events:
            self._lmcache_bridge = LMCacheKvEventBridge(
                f"http://127.0.0.1:{manager.config.http_port}", current_version=lambda: manager.current_version
            )

    async def TransferKv(self, request, context):
        """Reject peer transfers before SMG reads LMCache-specific instance metadata."""
        if self.kv_cache_manager is None or not self.kv_cache_manager.enabled:
            return await context.abort(grpc.StatusCode.UNIMPLEMENTED, "KV transfer requires LMCache.")
        return await super().TransferKv(request, context)

    async def SubscribeKvEvents(self, request, context):
        """Stream GPU and off-GPU cache events as one monotonic sequence."""
        if self._lmcache_bridge is None or (request.HasField("dp_rank") and request.dp_rank != 0):
            async for batch in super().SubscribeKvEvents(request, context):
                yield batch
            return

        dp_rank = request.dp_rank if request.HasField("dp_rank") else 0
        queue: asyncio.Queue = asyncio.Queue(maxsize=_QUEUE_SIZE)
        metadata_sent = asyncio.Event()
        vllm_done = asyncio.Event()
        gate = _MetadataGate(context, metadata_sent)

        async def pump_vllm() -> None:
            try:
                async for batch in VllmEngineServicer.SubscribeKvEvents(self, request, gate):
                    await queue.put(("batch", batch))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                await queue.put(("vllm_error", e))
            finally:
                vllm_done.set()
                await queue.put(("vllm_done", None))

        async def pump_lmcache() -> None:
            try:
                # Wait for the native generator to establish the stream. If it
                # ends first (for example, events were not enabled), do not
                while not metadata_sent.is_set():
                    if vllm_done.is_set():
                        return
                    try:
                        await asyncio.wait_for(metadata_sent.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                async for batch in self._lmcache_bridge.stream(context.cancelled):
                    await queue.put(("batch", batch))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                psrl_logger.warning(f"[LMCache] KV event bridge stopped: {e}")
            finally:
                await queue.put(("lmcache_done", None))

        tasks = [asyncio.create_task(pump_vllm()), asyncio.create_task(pump_lmcache())]
        sequence = 0
        vllm_finished = False
        lmcache_finished = False
        try:
            while not (vllm_finished and lmcache_finished):
                kind, item = await queue.get()
                if kind == "batch":
                    sequence += 1
                    item.sequence_number = sequence
                    item.dp_rank = dp_rank
                    yield item
                    continue
                if kind == "vllm_error":
                    psrl_logger.warning(f"[KVEvents] Native stream ended: {item}")
                    continue
                if kind == "lmcache_done":
                    lmcache_finished = True
                    tasks[1] = None
                    continue
                if kind == "vllm_done":
                    vllm_finished = True
                    tasks[0] = None
                    continue
                raise AssertionError(f"Unknown event queue item {kind!r}")
        finally:
            for task in tasks:
                if task is not None:
                    task.cancel()
