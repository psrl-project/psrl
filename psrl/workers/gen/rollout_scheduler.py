import logging
import os
import time

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock, hash_block_tokens, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.metrics.perf import PerfStats
from vllm.v1.metrics.stats import PrefixCacheStats, SchedulerStats
from vllm.v1.request import Request
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.utils import compute_iteration_details

from psrl.utils.logger import FileOnlyHandler

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


class RolloutScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Request IDs preempted while the waiting queue exceeded the threshold.
        self.preemption_req_ids: list[str] = []
        # The server supplies prefill logging settings through scheduler attributes.
        sc = self.scheduler_config
        self._pcomp_enable: bool = bool(getattr(sc, "psrl_prefill_composition_enable", False))
        self._pcomp_logger: logging.Logger | None = None
        self._pcomp_pending: dict[int, tuple[SchedulerOutput, float]] = {}
        self._pcomp_step: int = 0
        if self._pcomp_enable:
            logging_path = str(getattr(sc, "psrl_logging_path", "~/psrl_logs"))
            replica_idx = int(getattr(sc, "psrl_replica_idx", 0))
            self._pcomp_logger = logging.getLogger(f"psrl.prefill_composition.I{replica_idx}")
            self._pcomp_logger.propagate = False
            self._pcomp_logger.setLevel(logging.INFO)
            self._pcomp_logger.addHandler(FileOnlyHandler(logging_path, f"Prefill_I{replica_idx}"))

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        sched_out = super().schedule(throttle_prefills)
        if self._pcomp_enable:
            self._pcomp_pending[id(sched_out)] = (sched_out, time.perf_counter())
        return sched_out

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        if self._pcomp_enable:
            self._emit_prefill_composition(scheduler_output)
        return result

    def _emit_prefill_composition(self, scheduler_output: SchedulerOutput) -> None:
        entry = self._pcomp_pending.pop(id(scheduler_output), None)
        if entry is None:
            return
        _, sched_ts = entry
        host_ms = (time.perf_counter() - sched_ts) * 1000.0

        iteration_details = compute_iteration_details(scheduler_output)
        if iteration_details.num_ctx_requests == 0:
            return

        self._pcomp_step += 1
        M = scheduler_output.total_num_scheduled_tokens
        nseq = len(scheduler_output.num_scheduled_tokens)

        lines: list[str] = [
            f"step={self._pcomp_step} M={M} nseq={nseq} host_ms={host_ms:.1f}"
            f" ctx_reqs={iteration_details.num_ctx_requests}"
            f" ctx_tokens={iteration_details.num_ctx_tokens}"
            f" gen_reqs={iteration_details.num_generation_requests}"
        ]

        new_req_ids = {r.req_id for r in scheduler_output.scheduled_new_reqs}
        new_req_data = {r.req_id: r for r in scheduler_output.scheduled_new_reqs}
        cached_reqs = scheduler_output.scheduled_cached_reqs
        cached_num_computed = dict(zip(cached_reqs.req_ids, cached_reqs.num_computed_tokens))

        for idx, (req_id, q) in enumerate(scheduler_output.num_scheduled_tokens.items()):
            rid_short = req_id[-8:] if len(req_id) > 8 else req_id
            if req_id in new_req_ids:
                rd = new_req_data[req_id]
                hit = rd.num_computed_tokens
                # Attempt to read local vs external split non-destructively.
                req_obj = self.requests.get(req_id)
                pfs = getattr(req_obj, "prefill_stats", None) if req_obj else None
                if pfs is not None:
                    local_hit = pfs.num_local_cached_tokens
                    ext_hit = pfs.num_external_cached_tokens
                    prompt = pfs.num_prompt_tokens
                    hit_str = f"hit={hit}(L{local_hit}/E{ext_hit}) q={q} prompt={prompt}"
                else:
                    hit_str = f"hit={hit} q={q}"
                lines.append(f"  [{idx}] rid=..{rid_short} new    {hit_str}")
            elif cached_reqs.is_context_phase(req_id):
                ctx = cached_num_computed.get(req_id, 0)
                lines.append(f"  [{idx}] rid=..{rid_short} chunk  ctx={ctx} q={q}")
            else:
                ctx = cached_num_computed.get(req_id, 0)
                lines.append(f"  [{idx}] rid=..{rid_short} decode ctx={ctx} q={q}")

        self._pcomp_logger.info("\n".join(lines))  # type: ignore[union-attr]

    def psrl_get_runtime_stats(
        self,
    ) -> dict:
        """
        Read live queue state without draining iteration metrics or preemption events.
        """
        waiting = [*self.waiting, *self.skipped_waiting]
        requests = [*self.running, *waiting]
        return {
            "req_id_to_prompt_token_num": {req.request_id: req.num_prompt_tokens for req in requests},
            "req_id_to_response_token_num": {req.request_id: req.num_output_tokens for req in requests},
            "req_id_in_waiting": [req.request_id for req in waiting],
            "num_running_reqs": len(self.running),
            "num_waiting_reqs": len(waiting),
            "kv_cache_usage": self.kv_cache_manager.usage,
        }

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
    ) -> SchedulerStats | None:
        if not self.log_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None, "Prefix cache statistics are unavailable."
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = self.kv_metrics_collector.drain_events() if self.kv_metrics_collector is not None else []
        spec_stats = spec_decoding_stats
        connector_stats_payload = kv_connector_stats.data if kv_connector_stats else None
        req_id_to_prompt_token_num = {req_id: req.num_prompt_tokens for req_id, req in self.requests.items()}
        req_id_to_response_token_num = {req_id: req.num_output_tokens for req_id, req in self.requests.items()}
        req_id_in_waiting = [req.request_id for req in self.waiting]
        # NOTE(lhy): Add abort IDs, per-request token counts, and waiting IDs to `SchedulerStats`. Clear preemption IDs
        # per snapshot.
        preemption_req_ids = self.preemption_req_ids
        self.preemption_req_ids = []
        return SchedulerStats(
            req_id_to_prompt_token_num=req_id_to_prompt_token_num,
            req_id_to_response_token_num=req_id_to_response_token_num,
            req_id_in_waiting=req_id_in_waiting,
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.waiting),
            num_skipped_waiting_reqs=len(self.skipped_waiting),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            preemption_req_ids=preemption_req_ids,
        )

    # --- PSRL GPU Block Pool ---

    def _psrl_get_caching_hash_fn(self):
        """
        Return the token-hashing function used by the block pool.

        Reads prefix_caching_hash_algo from self.vllm_config (available on the Scheduler).
        """
        from vllm.utils.hashing import get_hash_fn_by_name

        hash_algo = self.vllm_config.cache_config.prefix_caching_hash_algo
        return get_hash_fn_by_name(hash_algo)

    def _psrl_gpu_prefix_blocks(self, tokens: list[int]) -> list[KVCacheBlock]:
        """Return the GPU blocks currently caching ``tokens``' reusable prefix."""
        block_pool = self.kv_cache_manager.block_pool
        hash_block_size = block_pool.hash_block_size
        hash_fn = self._psrl_get_caching_hash_fn()
        init_none_hash(hash_fn)

        block_hashes: list[BlockHash] = []
        prev_hash = None
        num_hashed = len(tokens) - len(tokens) % hash_block_size
        for start in range(0, num_hashed, hash_block_size):
            prev_hash = hash_block_tokens(hash_fn, prev_hash, tokens[start : start + hash_block_size], None)
            block_hashes.append(prev_hash)
        if not block_hashes:
            return []

        hit_blocks, _, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
            block_hashes, max(0, len(tokens) - 1)
        )
        blocks: list[KVCacheBlock] = []
        seen: set[int] = set()
        for group_blocks in hit_blocks:
            for block in group_blocks:
                if block.is_null or block.block_id in seen:
                    continue
                seen.add(block.block_id)
                blocks.append(block)
        return blocks

    def psrl_pin_gpu(self, tokens: list[int]) -> int:
        """Pin GPU prefix-cache blocks for ``tokens`` by incrementing ``ref_cnt``."""
        assert tokens, "tokens must be a non-empty list."
        if not hasattr(self, "_psrl_pinned_block_ids"):
            self._psrl_pinned_block_ids: set[int] = set()

        block_pool = self.kv_cache_manager.block_pool
        pinned = 0
        blocks_to_touch = []
        for block in self._psrl_gpu_prefix_blocks(tokens):
            if block.ref_cnt == 0 and block.block_id not in self._psrl_pinned_block_ids:
                blocks_to_touch.append(block)
                self._psrl_pinned_block_ids.add(block.block_id)
                pinned += 1
        if blocks_to_touch:
            block_pool.touch(blocks_to_touch)
            for block in blocks_to_touch:
                assert block.ref_cnt > 0, (
                    f"Invalid block reference count after touch: block_id={block.block_id}, ref_cnt={block.ref_cnt}."
                )
        psrl_logger.debug(f"[LMCache] Scheduler GPU pin: blocks={pinned}, token_count={len(tokens)}.")
        return pinned

    def psrl_unpin_gpu(self, tokens: list[int]) -> int:
        """Unpin GPU prefix-cache blocks for ``tokens`` by decrementing ``ref_cnt``."""
        assert tokens, "tokens must be a non-empty list."
        if not hasattr(self, "_psrl_pinned_block_ids"):
            self._psrl_pinned_block_ids: set[int] = set()

        block_pool = self.kv_cache_manager.block_pool
        owned = {block.block_id for block in self._psrl_gpu_prefix_blocks(tokens)}
        freed = 0
        for block_id in sorted(owned & self._psrl_pinned_block_ids):
            block = block_pool.blocks[block_id]
            assert block.ref_cnt > 0, (
                f"Invalid block reference count before free_blocks: block_id={block_id}, "
                f"ref_cnt={block.ref_cnt}. Cannot unpin a block with ref_cnt <= 0."
            )
            block_pool.free_blocks([block])
            self._psrl_pinned_block_ids.discard(block_id)
            freed += 1
        psrl_logger.debug(f"[LMCache] Scheduler GPU unpin: blocks={freed}, token_count={len(tokens)}.")
        return freed

    def psrl_unpin_all_gpu(self) -> int:
        """
        Unpin every GPU block PSRL pinned.

        vLLM refuses to reset the prefix cache while any block is referenced, so
        a weight update releases PSRL's pins before clearing the cache. Freeing
        by id also covers blocks whose hash map entry was already dropped.

        Returns:
            int: Number of blocks unpinned.
        """
        if not hasattr(self, "_psrl_pinned_block_ids"):
            return 0
        block_pool = self.kv_cache_manager.block_pool
        freed = 0
        for block_id in sorted(self._psrl_pinned_block_ids):
            block = block_pool.blocks[block_id]
            if block.ref_cnt <= 0:
                continue
            block_pool.free_blocks([block])
            freed += 1
        self._psrl_pinned_block_ids.clear()
        psrl_logger.debug(f"[LMCache] Scheduler GPU unpin-all: blocks={freed}.")
        return freed

    def _preempt_request(self, request: Request, timestamp: float, drop_stale_output: bool = False) -> None:
        """Preempt a request and put it back to the waiting queue.

        The base method owns block freeing, in-flight output invalidation, and
        the waiting-queue requeue. PSRL layers its own requeue bookkeeping on
        top.
        """
        super()._preempt_request(request, timestamp, drop_stale_output)

        # NOTE(claude): Record `QUEUED` immediately after `PREEMPTED` so resumed
        # scheduler wait time starts at requeue.
        if self.log_stats:
            request.record_event(EngineCoreEventType.QUEUED, timestamp)

        # NOTE(claude): Save output count to detect the first decode token after preemption.
        request._psrl_cycle_output_token_baseline = request.num_output_tokens

        threshold = getattr(self.scheduler_config, "preemption_notification_threshold", None)
        if self.log_stats and threshold is not None and len(self.waiting) > threshold:
            self.preemption_req_ids.append(request.request_id)
