import argparse
import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import wraps
from pprint import pprint
from typing import Any

import aiohttp
import ray
from grpc_reflection.v1alpha import reflection
from omegaconf import OmegaConf
from ray.actor import ActorHandle
from smg_grpc_proto import vllm_engine_pb2, vllm_engine_pb2_grpc
from smg_grpc_servicer.vllm.preemption import PreemptionStatLogger
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import reduce_tensor
from verl.single_controller.ray import RayWorkerGroup
from verl.utils.device import get_resource_name
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.net_utils import is_valid_ipv6_address
from verl.utils.profiler import build_vllm_profiler_args
from verl.workers.config import HFModelConfig
from verl.workers.rollout.replica import RolloutMode
from verl.workers.rollout.utils import qwen2_5_vl_dedup_image_tokens
from verl.workers.rollout.vllm_rollout.utils import (
    VLLM_LORA_INT_ID,
    VLLM_LORA_NAME,
    VLLM_LORA_PATH,
    build_cli_args_from_config,
    get_vllm_max_lora_rank,
)
from verl.workers.rollout.vllm_rollout.vllm_async_server import (
    vLLMHttpServer,
    vLLMReplica,
)
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.pooling_params import PoolingParams
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine import PauseMode
from vllm.v1.engine.async_llm import AsyncLLM

import grpc
from psrl.utils.common.nixl_metadata import ClientInfoUpdates
from psrl.utils.common.tms_env import prepend_python_library_path
from psrl.utils.kv_cache import KVCacheManager, resolve_backend
from psrl.utils.logger import (
    DualOutputHandler,
    EventType,
    get_worker_info,
    log_begin_event,
    log_dual_events,
    log_end_event,
    log_single_event,
)
from psrl.utils.ray import shared_pull_model_context_async
from psrl.workers.config import RolloutConfig
from psrl.workers.gen.kv_cache import build_kv_cache_manager
from psrl.workers.gen.lmcache_servicer import PSRLVllmEngineServicer
from psrl.workers.gen.smg_adapter import (
    build_worker_registration_payload,
    is_cache_aware_method,
)
from psrl.workers.gen.stats_collector import DPLBStatCollector
from psrl.workers.gen.utils import DEFAULT_MAX_CONNECTIONS, DEFAULT_TIMEOUT, TokenOutput
from psrl.workers.gen.zmq_queue import ZMQPushQueue
from psrl.workers.ps.request_status_tracker import PSRL_RequestStatus

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


def _with_generation_admission(generate: Callable) -> Callable:
    """Protect the version read and PS status updates as well as the engine call."""

    @wraps(generate)
    async def admitted(self, *args, **kwargs):
        if not self._requires_cache_barrier:
            return await generate(self, *args, **kwargs)
        servicer = self.grpc_servicer
        if not servicer.begin_generate_admission():
            return None
        try:
            return await generate(self, *args, **kwargs)
        finally:
            servicer.finish_generate_admission()

    return admitted


def _weight_arena_config_dict(psrl_config) -> dict[str, Any]:
    nixl_config = psrl_config.get("nixl", {}) or {}
    arena_config = nixl_config.get("weight_arena", {}) or {}
    if OmegaConf.is_config(arena_config):
        arena_config = OmegaConf.to_container(arena_config, resolve=True)
    if arena_config is None:
        return {}
    if not isinstance(arena_config, dict):
        raise TypeError(f"psrl.nixl.weight_arena must be a mapping, got {type(arena_config).__name__}.")
    return arena_config


def _weight_arena_worker_env(psrl_config, role: str) -> dict[str, str]:
    arena_config = _weight_arena_config_dict(psrl_config)
    if role == "reward":
        enabled = bool(arena_config.get("reward_enabled", False))
    elif role in ("rollout", "validate"):
        enabled = bool(arena_config.get("rollout_enabled", False))
    else:
        enabled = False
    if not enabled:
        return {}

    if role != "reward" and psrl_config.get("ps_mode") not in ("nixl_cpu", "nixl_gpu"):
        raise RuntimeError(f"psrl.nixl.weight_arena for role={role} requires psrl.ps_mode to be nixl_cpu or nixl_gpu.")
    tms_config = psrl_config.get("tms", {}) or {}
    if tms_config.get("range") != "all":
        raise RuntimeError(f"psrl.nixl.weight_arena for role={role} requires psrl.tms.range=all.")
    return {"PSRL_VLLM_WEIGHT_ARENA": "1", "VLLM_PSRL_WEIGHT_ARENA": "1"}


@dataclass
class GenInterface:
    """Info for the PSRL GenWorker."""

    role: str
    rollout_replica_idx: int
    ps_manager_handle: ray.actor.ActorHandle | None = None  # None for reward model (no PS sync)
    status_endpoint: str | None = None  # None / "" → no ZMQ status reporting (reward model path)


class PSRL_vLLMHttpServer(vLLMHttpServer):
    def __init__(
        self,
        psrl_config,
        config: RolloutConfig,
        model_config: HFModelConfig,
        rollout_mode: RolloutMode,
        workers: list[ActorHandle],
        replica_rank: int,
        node_rank: int,
        gpus_per_node: int,
        nnodes: int,
        cuda_visible_devices: str,
        gen_interface: GenInterface,
    ):
        super().__init__(
            config,
            model_config,
            rollout_mode,
            workers,
            replica_rank,
            node_rank,
            gpus_per_node,
            nnodes,
            cuda_visible_devices,
        )

        # Rollout model weights are loaded by pulling from PS. Reward models have
        # no PS and restore their checkpoint weights through the worker extension.
        self._reward_model_load_format = config.load_format or "auto"
        self.config.load_format = "dummy"

        self.psrl_config = psrl_config
        self.gen_interface = gen_interface
        self.status_queue = None

        self.stat_collector = None
        self.curr_rollout_instance_model_version = None

        if self.psrl_config.rollout_coordination.redundant_rollout.enable:
            self.avg_max_active_tasks_len = (
                self.psrl_config.rollout_coordination.redundant_rollout.redundant_global_batch_size
                * self.psrl_config.rollout_coordination.redundant_rollout.redundant_rollout_n
                // self.psrl_config.deployment.n_rollout_instances
            )
        else:
            self.avg_max_active_tasks_len = (
                self.psrl_config.staleness_buffer_entries
                * self.psrl_config.rollout_n
                // self.psrl_config.deployment.n_rollout_instances
            )
        self.log_active_tasks_interval = max(self.avg_max_active_tasks_len // 8, 1)
        self.active_task_num = {}
        self._active_since: dict[int, float] = {}

        # Async event management
        self._is_init_model = asyncio.Event()
        self._is_init_nixl_client = asyncio.Event()

        # NIXL
        self.nixl_storage_client = None
        self.unified_state_dict = None
        self.unified_sharding_dict = None

        # NIXL cache
        self._cached_ps_nixl_agent_names = None
        self._cached_ps_nixl_gen_storage_client_names = None

        # Gateway HTTP client (connection pooled)
        self._gateway_client: aiohttp.ClientSession | None = None
        self._max_connections = DEFAULT_MAX_CONNECTIONS
        self._timeout = DEFAULT_TIMEOUT

        # For async model pulling
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

        self.kv_cache_manager: KVCacheManager | None = None
        self._lmcache_nodes: list[ActorHandle] = []
        self._headless_stopping = False
        self._cache_watch: asyncio.Task | None = None
        self._sync_paused = False
        self._cache_owner: asyncio.Task | None = None
        self._sleep_level: int | None = None
        self._weights_ready = True
        self._shutdown_lock = asyncio.Lock()

        # NOTE(linsh): Detect pooling models before `generate` selects the inference path.
        self.is_pooling_model = config.get("runner", "generate") == "pooling"
        # Populated after engine startup. Generative models retain `None`.
        self.pooling_params: PoolingParams | None = None

    def _validate_configs(self) -> None:
        """
        Defer context validation to vLLM engine creation, which applies HF overrides.
        """

    async def is_init_model(self):
        self._is_init_model.set()

    async def collective_rpc(
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict[str, Any] | None = None,
    ):
        return await self.engine.collective_rpc(
            method=method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
        )

    def _is_reward_model(self) -> bool:
        """Identify static reward servers in the current server/replica layout."""
        return self.gen_interface.ps_manager_handle is None

    def _tms_weights_cpu_backup_enabled(self) -> bool:
        """Return the effective TMS backup policy for this vLLM worker.

        Reward weight arenas already keep a persistent CPU copy and reward
        coordination uses level-2 sleep. A second TMS CPU backup would retain
        another copy of the same model and defeat the full-release path.
        """
        arena_config = _weight_arena_config_dict(self.psrl_config)
        if self._is_reward_model() and arena_config.get("reward_enabled", False):
            return False
        return bool(self.config.enable_weights_cpu_backup)

    def _should_load_reward_weights_at_start(self) -> bool:
        """Match the previous worker lifecycle for elastic and non-elastic reward models."""
        weight_arena_config = _weight_arena_config_dict(self.psrl_config)
        reward_arena_enabled = bool(weight_arena_config.get("reward_enabled", False))

        deployment_config = self.psrl_config.get("deployment", {}) or {}
        elastic_config = deployment_config.get("elastic", {}) or {}
        elastic_enabled = bool(elastic_config.get("enable", False))
        return reward_arena_enabled or not elastic_enabled

    async def _preload_reward_weights_to_cpu_cache(self) -> None:
        """Prepare checkpoint-backed CPU weights for level-2 reward-model wake-ups."""
        results = await self.collective_rpc(
            method="preload_weights_to_cpu_cache",
            args=(self.model_config.path, self._reward_model_load_format),
        )
        if results is None:
            raise RuntimeError("Reward model failed to preload weights to CPU cache.")
        psrl_logger.info(
            "Preloaded reward-model checkpoint weights to CPU cache on replica=%s.",
            self.get_replica_idx(),
        )

    async def _load_reward_weights_from_cpu_cache(self) -> None:
        """Restore reward-model weights after level-2 sleep released GPU storage."""
        loaded_params = await self.collective_rpc(
            method="load_weights_from_cpu_cache",
            args=(),
        )
        if loaded_params is None:
            raise RuntimeError("Reward model failed to load weights from CPU cache.")

    def _get_worker_extension_cls(self) -> str:
        return "psrl.workers.gen.vllm_extension.vLLMWorkerExtension"

    async def _build_kv_cache_manager(self) -> KVCacheManager:
        return await build_kv_cache_manager(
            self.psrl_config,
            self.config,
            tag=self.gen_interface.role,
            is_reward_model=self._is_reward_model(),
            model=str(self.model_config.path),
            replica=self.get_replica_idx(),
            node_rank=self.node_rank,
            nnodes=self.nnodes,
            gpus_per_node=self.gpus_per_node,
        )

    def _build_kv_events_args(self) -> dict:
        """
        Build vLLM `kv_events_config` for SMG event-driven routing.

        Returns an args fragment enabling the native ZMQ KV-event publisher when
        the rollout router uses the cache-aware strategy. Returns ``{}`` (no
        publisher) otherwise, so the feature is zero-cost when unused.

        Each DP rank uses an independent ZMQ port derived from `base_port`.
        """
        routing_method = self.psrl_config.rollout_coordination.routing_strategy.method
        if not is_cache_aware_method(routing_method):
            return {}

        # Allocate a free base port on this server's host (same PortScanner used
        # for LMCache worker ports) so the publisher endpoint never collides.
        from psrl.utils.common.http_utils import get_host_info
        from psrl.utils.nixl.port_scanner import get_port_scanner

        _, worker_ip = get_host_info()
        port_scanner = get_port_scanner(worker_ip)
        base_port = ray.get(port_scanner.find_free_port.remote())

        instance_id = f"psrl_instance_{self.get_replica_idx()}"
        kv_events_config = {
            "enable_kv_cache_events": True,
            "publisher": "zmq",
            "endpoint": f"tcp://*:{base_port}",
            "topic": f"kv@{instance_id}",
        }
        psrl_logger.info(
            f"[KVEvents] Publishing KV cache events on tcp://{worker_ip}:{base_port} "
            f"(topic=kv@{instance_id}, +dp_rank per rank)"
        )
        return {"kv_events_config": kv_events_config}

    async def launch_server(
        self,
        master_address: str | None = None,
        master_port: int | None = None,
        dp_rpc_port: int | None = None,
        *,
        headless_servers: list[ActorHandle] | None = None,
    ):
        try:
            if headless_servers:
                backend = resolve_backend(
                    self.psrl_config,
                    self.config,
                    self.gen_interface.role,
                    is_reward_model=self._is_reward_model(),
                )
                if backend == "lmcache":
                    self._lmcache_nodes = headless_servers
            await self._launch_server(master_address, master_port, dp_rpc_port)
        except BaseException:
            await self.shutdown()
            raise

    async def _watch_cache(self) -> None:
        try:
            await self.kv_cache_manager.watch()
        except RuntimeError:
            psrl_logger.exception("[KVCache] Cache service exited. Stopping the rollout server.")
            await self.shutdown()

    async def _serve_lmcache_node(self, args: argparse.Namespace) -> None:
        """
        Reap the local MP server before a headless worker exits.
        """

        def serve() -> None:
            from verl.workers.rollout.vllm_rollout.utils import SuppressSignalInThread
            from vllm.entrypoints.cli.serve import run_headless

            args.api_server_count = 0
            with SuppressSignalInThread():
                run_headless(args)

        try:
            await asyncio.to_thread(serve)
        except (Exception, SystemExit):
            psrl_logger.exception("[LMCache] Headless vLLM worker stopped.")
        finally:
            try:
                await self.shutdown()
            finally:
                # Match veRL's failure signal after releasing the node's detached MP process.
                if not self._headless_stopping:
                    os._exit(1)

    def prepare_headless_shutdown(self) -> None:
        """
        Keep the actor alive for acknowledgement while its workers unregister from LMCache.
        """
        self._headless_stopping = True

    async def _wait_for_lmcache_nodes(self, requests: list[ray.ObjectRef], timeout_s: float) -> None:
        """
        Settle every RPC before advancing the replica to the next lifecycle phase.
        """
        results = await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), timeout_s)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _shutdown_engine(self) -> None:
        """
        Keep each MP server available until its vLLM workers can unregister.
        """
        nodes = self._lmcache_nodes
        try:
            if nodes:
                await self._wait_for_lmcache_nodes(
                    [node.prepare_headless_shutdown.remote() for node in nodes], timeout_s=10
                )
        finally:
            try:
                if getattr(self, "engine", None) is not None:
                    self.engine.shutdown()
                    self.engine = None
            finally:
                if nodes:
                    await self._wait_for_lmcache_nodes([node.shutdown.remote() for node in nodes], timeout_s=20)
                    self._lmcache_nodes = []

    async def shutdown(self) -> None:
        """
        Stop admission and the engine before releasing the cache service.
        """
        async with self._shutdown_lock:
            if self._cache_watch is not None and self._cache_watch is not asyncio.current_task():
                self._cache_watch.cancel()
                await asyncio.gather(self._cache_watch, return_exceptions=True)
            self._cache_watch = None
            try:
                if getattr(self, "_grpc_server", None) is not None:
                    await self._grpc_server.stop(grace=0)
                    self._grpc_server = None
                servicer = getattr(self, "grpc_servicer", None)
                if servicer is not None and getattr(servicer, "_kv_replay_hub", None) is not None:
                    await servicer._kv_replay_hub.stop()
                    servicer._kv_replay_hub = None
                if self._gateway_client is not None:
                    await self._gateway_client.close()
                    self._gateway_client = None
            finally:
                try:
                    await self._shutdown_engine()
                finally:
                    if self.kv_cache_manager is not None:
                        await self.kv_cache_manager.close()
                    if self.status_queue is not None:
                        self.status_queue.close()
                    for name in ("_master_sock", "_dp_rpc_sock", "_dp_master_sock"):
                        sock = getattr(self, name, None)
                        if sock is not None:
                            sock.close()

    async def _launch_server(
        self, master_address: str | None = None, master_port: int | None = None, dp_rpc_port: int | None = None
    ):
        """Launch the vLLM HTTP server with PSRL-specific setup.

        AGENT(verl): This method is adapted from the original vLLMHttpServer.launch_server in verl.
        The main differences are:
        1. Additional setup for PSRL features (e.g., rollout scheduler, stat collector, scheduler abort processor).
        2. Use gRPC mode.
        """
        if self.node_rank != 0:
            assert master_address and master_port and dp_rpc_port, (
                "non-master node should provide master_address, master_port and dp_rpc_port"
            )
            self._master_address = master_address
            self._master_port = master_port
            self._dp_rpc_port = dp_rpc_port

        # 1. setup vllm serve cli args
        engine_kwargs = self.config.get("engine_kwargs", {}).get("vllm", {}) or {}
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}
        if self.config.get("limit_images", None):  # support for multi-image data
            engine_kwargs["limit_mm_per_prompt"] = {"image": self.config.get("limit_images")}

        self._preprocess_engine_kwargs(engine_kwargs)

        # Override default generation config from hugging face model config,
        # user can still override them by passing kwargs in each request.
        override_generation_config = self._get_override_generation_config()
        psrl_logger.info(f"override_generation_config: {override_generation_config}")

        psrl_logger.info(f"enable_sleep_mode: {self.config.enable_sleep_mode}")
        if not self.config.enable_sleep_mode:
            from verl.utils.device import set_expandable_segments

            set_expandable_segments(True)

        from verl.utils.vllm.vllm_quant_utils import set_default_vllm_quantization_backends

        hf_overrides = self._apply_quantization()
        quantization_config = hf_overrides.get("quantization_config") or getattr(
            self.model_config.hf_config, "quantization_config", None
        )
        set_default_vllm_quantization_backends(quantization_config, engine_kwargs)

        compilation_config = engine_kwargs.pop("compilation_config", None) or {}
        if isinstance(compilation_config, str):
            compilation_config = json.loads(compilation_config)
        compilation_config.setdefault("cudagraph_mode", "FULL_AND_PIECEWISE")

        # FULL cuda graph is not yet supported with DCP, downgrade to PIECEWISE
        dcp_size = engine_kwargs.get("decode_context_parallel_size", 1) or 1
        if dcp_size > 1 and compilation_config["cudagraph_mode"] == "FULL_AND_PIECEWISE":
            psrl_logger.warning(
                "FULL cuda graph is not supported with DCP (decode_context_parallel_size=%d), "
                "downgrading cudagraph_mode to PIECEWISE.",
                dcp_size,
            )
            compilation_config["cudagraph_mode"] = "PIECEWISE"
        if self.config.cudagraph_capture_sizes:
            compilation_config["cudagraph_capture_sizes"] = list(self.config.cudagraph_capture_sizes)

        compilation_config = json.dumps(compilation_config)
        args = {
            "grpc": True,  # AGENT(VERL): use gRPC server in PSRL, different from verl
            "dtype": self.config.dtype,
            "load_format": self.config.load_format,
            "skip_tokenizer_init": False,
            "distributed_executor_backend": "mp",
            "worker_extension_cls": self._get_worker_extension_cls(),
            "trust_remote_code": self.model_config.trust_remote_code,
            "max_model_len": self.config.max_model_len,
            "max_num_seqs": self.config.max_num_seqs,
            "enable_chunked_prefill": self.config.enable_chunked_prefill,
            "max_num_batched_tokens": self.config.max_num_batched_tokens,
            "enable_prefix_caching": self.config.enable_prefix_caching,
            "enable_sleep_mode": self.config.enable_sleep_mode,
            "enable_nccl_comm_suspend": self.config.enable_nccl_comm_suspend,
            "logprobs_mode": self.config.logprobs_mode,
            "enforce_eager": self.config.enforce_eager,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "disable_log_stats": self.config.disable_log_stats,
            "tensor_parallel_size": self.config.tensor_model_parallel_size,
            "seed": self.replica_rank + (self.config.get("seed") or 0),
            "override_generation_config": json.dumps(override_generation_config),
            "hf_overrides": hf_overrides,
            "scheduling_policy": self.config.scheduling_policy,
            "compilation_config": compilation_config,
            # AGENT(VERL): thread runner/task through for pooling model support in PSRL
            "runner": self.config.get("runner", "generate"),
            **engine_kwargs,
        }

        self.kv_cache_manager = await self._build_kv_cache_manager()
        if self._headless_stopping:
            raise RuntimeError("Replica shutdown started while the local MP server was starting.")
        args.update(self.kv_cache_manager.get_engine_kwargs())

        # SMG consumes the merged GPU and LMCache event stream through localhost.
        kv_events_args = self._build_kv_events_args()
        if kv_events_args:
            args.update(kv_events_args)

        # update profiler args
        profiler_args = build_vllm_profiler_args(
            self.profiler_controller.config, self.profiler_controller.tool_config, self.replica_rank
        )
        args.update(profiler_args)

        if self.config.prometheus.enable:
            if self.config.prometheus.served_model_name:
                # Extract model name from path if it's a full path
                served_model_name = self.config.prometheus.served_model_name
                if "/" in served_model_name:
                    # If it's a full path, extract the last part as model name
                    served_model_name = served_model_name.split("/")[-1]
                args["served_model_name"] = served_model_name

        # MTP applies only to LLM models, not diffusion models.
        if self.config.mtp is not None and self.config.mtp.enable and self.config.mtp.enable_rollout:
            speculative_config = {
                "method": self.config.mtp.method,
                "num_speculative_tokens": self.config.mtp.num_speculative_tokens,
            }
            args["speculative_config"] = speculative_config

        # Always report data_parallel_size so SMG's DP discovery step can find it
        # in the gRPC server_info response (required for worker registration).
        args["data_parallel_size"] = self.config.data_parallel_size
        if self.config.data_parallel_size > 1:
            assert self.gpus_per_node % self.config.tensor_model_parallel_size == 0, (
                "gpus_per_node should be divisible by tensor_model_parallel_size"
            )
            data_parallel_size_local = self.gpus_per_node // self.config.tensor_model_parallel_size
            assert len(self.workers) == data_parallel_size_local * self.config.tensor_model_parallel_size, (
                f"num workers ({len(self.workers)}) should be equal to "
                f"dp_size_local ({data_parallel_size_local}) * tp_size ({self.config.tensor_model_parallel_size})"
            )
            dp_args = {
                "data_parallel_size_local": data_parallel_size_local,
                "data_parallel_start_rank": self.node_rank * data_parallel_size_local,
                "data_parallel_address": self._master_address,
                "data_parallel_rpc_port": self._dp_rpc_port,
            }
            args.update(dp_args)

        args.update({"enable_expert_parallel": self.config.expert_parallel_size > 1})

        # used for torch.distributed.init_process_group
        if self.nnodes > 1:
            args.update(
                {
                    "master_addr": self._master_address,
                    "master_port": self._master_port,
                    "node_rank": self.node_rank,
                    "nnodes": self.nnodes,
                    "data_parallel_address": self._master_address,
                    "data_parallel_rpc_port": self._dp_rpc_port,
                }
            )

        # update lora-related args
        lora_rank = self.model_config.lora.get("rank", 0)
        if lora_rank <= 0:
            lora_rank = (
                self.model_config.lora_rank
            )  # FIXME: fallback to lora_rank for now, we should unify lora settings.

        if self.model_config.lora.get("merge", False):
            lora_rank = 0

        if lora_rank > 0:
            lora_args = {
                "enable_lora": True,
                "max_loras": 1,
                "max_lora_rank": get_vllm_max_lora_rank(lora_rank),
            }
            if self.model_config.lora.get("fully_sharded_loras", False):
                lora_args["fully_sharded_loras"] = True
            args.update(lora_args)

        # Routing Replay
        if self.config.enable_rollout_routing_replay:
            args.update({"enable_return_routed_experts": True})

        # AGENT(VERL): setup rollout scheduler for PSRL
        args["scheduler_cls"] = "psrl.workers.gen.rollout_scheduler.RolloutScheduler"
        weight_arena_config = _weight_arena_config_dict(self.psrl_config)
        args["additional_config"] = {
            "enable_weights_cpu_backup": self._tms_weights_cpu_backup_enabled(),
            "psrl_nixl_weight_arena": weight_arena_config,
            "psrl_role": "reward" if self._is_reward_model() else "rollout",
            "instance_id": self.gen_interface.rollout_replica_idx,
        }

        server_args = ["serve", self.model_config.path] + build_cli_args_from_config(args)

        if self.replica_rank == 0:
            pprint(server_args)
            psrl_logger.info(f"{server_args=}")

        CMD_MODULES = self._get_cli_modules()
        parser = FlexibleArgumentParser(description=self._get_cli_description())
        subparsers = parser.add_subparsers(required=False, dest="subparser")
        cmds = {}
        for cmd_module in CMD_MODULES:
            new_cmds = cmd_module.cmd_init()
            for cmd in new_cmds:
                cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
                cmds[cmd.name] = cmd
        server_args = parser.parse_args(args=server_args)
        server_args.model = server_args.model_tag
        if server_args.subparser in cmds:
            cmds[server_args.subparser].validate(server_args)

        # 3. launch server
        if self.node_rank == 0:
            await self.run_server(server_args)
        elif self.kv_cache_manager.enabled:
            self.task = asyncio.create_task(self._serve_lmcache_node(server_args))
        else:
            await self.run_headless(server_args)

        # AGENT(VERL): log server launch completion for PSRL
        if self.node_rank == 0:
            self.log_prefix = f"vLLMHTTPServer_Replica{self.get_replica_idx()}"
            psrl_logger.addHandler(DualOutputHandler(self.psrl_config.logging_path, self.log_prefix))
            psrl_logger.info(f"Initialized on {get_worker_info()}.")

    async def run_server(self, args: argparse.Namespace):
        engine_args = AsyncEngineArgs.from_cli_args(args)
        usage_context = UsageContext.OPENAI_API_SERVER
        vllm_config = engine_args.create_engine_config(usage_context=usage_context)
        self.kv_cache_manager.validate_engine(vllm_config)
        vllm_config.parallel_config.data_parallel_master_port = self._dp_master_port
        # AGENT(VERL): wire preemption_notification_threshold into vLLM for the PSRL gateway loopback.
        vllm_config.scheduler_config.preemption_notification_threshold = (
            self.psrl_config.rollout_coordination.routing_strategy.max_num_waiting_reqs_after_preemption
        )
        # Wire prefill composition logging config into SchedulerConfig so RolloutScheduler
        # can read them directly without relying on environment variables.
        vllm_config.scheduler_config.psrl_prefill_composition_enable = (
            self.psrl_config.profile.prefill_composition.enable
        )
        vllm_config.scheduler_config.psrl_logging_path = str(self.psrl_config.logging_path)
        vllm_config.scheduler_config.psrl_replica_idx = self.get_replica_idx()

        from vllm_patches.env import tms_enabled

        if tms_enabled():
            vllm_config.model_config.sleep_mode_backend = "tms"
            psrl_logger.info("Using vLLM sleep-mode backend: tms.")

        fn_args = set(dict(inspect.signature(AsyncLLM.from_vllm_config).parameters).keys())
        kwargs = {}
        if "enable_log_requests" in fn_args:
            kwargs["enable_log_requests"] = engine_args.enable_log_requests
        if "disable_log_stats" in fn_args:
            kwargs["disable_log_stats"] = engine_args.disable_log_stats

        # AGENT(VERL): apply stat logger patch for PSRL
        # NOTE(linsh): enable custom stat collection for PSRL
        self.preemption_queue: asyncio.Queue = asyncio.Queue(maxsize=0)
        self.psrl_preemption_logger = PreemptionStatLogger(
            vllm_config,
            engine_index=0,
            preemption_queue=self.preemption_queue,
        )

        def preemption_logger_factory(_vllm_config, _engine_index=0):
            return self.psrl_preemption_logger

        if not self.config.disable_log_stats and self.psrl_config.status_collection.enable:
            self.stat_collector = DPLBStatCollector(
                vllm_config,
                self.psrl_config,
                self.get_replica_idx(),
                self.gen_interface.role,
            )
            self.stat_collector.begin_record()
            _endpoint = self.gen_interface.status_endpoint or ""
            self.status_queue = ZMQPushQueue(_endpoint)
            self.stat_collector.init_output_queue(self.status_queue)
            for data_parallel_rank in range(self.config.data_parallel_size):
                self.stat_collector.record_model_version_update(0, data_parallel_rank)

            def dplb_stat_logger_factory(_vllm_config, _engine_index=0):
                return self.stat_collector

            kwargs["stat_loggers"] = [dplb_stat_logger_factory, preemption_logger_factory]
        else:
            kwargs["stat_loggers"] = [preemption_logger_factory]

        engine_client = AsyncLLM.from_vllm_config(vllm_config=vllm_config, usage_context=usage_context, **kwargs)
        self.engine = engine_client
        self.config.max_model_len = vllm_config.model_config.max_model_len

        # Don't keep the dummy data in memory
        await engine_client.reset_mm_cache()
        await engine_client.collective_rpc(
            method="monkey_patch_model", kwargs={"vocab_size": len(self.model_config.tokenizer)}
        )

        if self.replica_rank == 0 and self.node_rank == 0:
            psrl_logger.info(f"Initializing a V1 LLM engine with config: {vllm_config}")

        # AGENT(VERL): use gRPC server instead of HTTP server in PSRL

        assert self.kv_cache_manager is not None, "kv_cache_manager must be initialized before engine startup."
        self.kv_cache_manager.attach_engine(engine_client)
        if self.kv_cache_manager.requires_barrier is True:
            await self.pause_generation(clear_cache=False)
            await self.kv_cache_manager.drain(require_empty=True)
            await self.resume_generation()
            self._cache_watch = asyncio.create_task(self._watch_cache())
        psrl_logger.info("[KVCacheManager]: Engine attached after vLLM server initialization.")

        if self._is_reward_model():
            await self._preload_reward_weights_to_cpu_cache()
            if self._should_load_reward_weights_at_start():
                await self._load_reward_weights_from_cpu_cache()

        # self._server_port, self._server_task = await run_unvicorn(app, args, self._server_address)
        self._server_port = await self._start_grpc_server(engine_client)

        # NOTE(linsh): Initialize `PoolingParams` only for pooling models.
        if self.is_pooling_model:
            normalize = self.config.reward_kwargs.get("normalize", False)
            use_activation = self.config.reward_kwargs.get("use_activation", False)
            pooling_task = self.config.get("task", "classify")
            self.pooling_params = PoolingParams(
                normalize=normalize,
                use_activation=use_activation,
                task=pooling_task,
            )
            psrl_logger.info(
                "Initialized PoolingParams for pooling model: normalize=%s, use_activation=%s, task=%s",
                normalize,
                use_activation,
                pooling_task,
            )

    async def _start_grpc_server(self, engine_client: "AsyncLLM") -> int:
        """
        Start the engine gRPC server and return its bound port.

        The bound port is required for subsequent SMG registration.
        """
        start_time = time.time()
        kv_transfer_cfg = self.psrl_config.rollout_coordination.routing_strategy.get("kv_transfer", {})
        kv_transfer_enabled = bool(kv_transfer_cfg.get("enable", False))
        stats_log_interval_s = float(kv_transfer_cfg.get("stats_log_interval_s", 30)) if kv_transfer_enabled else 0.0
        servicer = PSRLVllmEngineServicer(
            engine_client,
            start_time,
            preemption_queue=self.preemption_queue,
            kv_cache_manager=self.kv_cache_manager,
            kv_transfer_stats_log_interval_s=stats_log_interval_s,
            enable_kv_event_replay=self.psrl_config.rollout_gateway.enable_kv_event_replay,
            cache_aware=is_cache_aware_method(self.psrl_config.rollout_coordination.routing_strategy.method),
        )
        self.grpc_servicer = servicer

        server = grpc.aio.server(
            options=[
                # Model outputs require unlimited message sizes.
                ("grpc.max_send_message_length", -1),
                ("grpc.max_receive_message_length", -1),
                # Allow keepalive pings every 10 seconds without active calls.
                ("grpc.http2.min_recv_ping_interval_without_data_ms", 10000),
                ("grpc.keepalive_permit_without_calls", True),
                # Unlimited ping strikes prevent simultaneous channel setup from
                # terminating the shared HTTP/2 transport.
                ("grpc.http2.max_ping_strikes", 0),
            ],
        )
        vllm_engine_pb2_grpc.add_VllmEngineServicer_to_server(servicer, server)

        # Enable gRPC reflection so ``grpcurl`` and SMG's health-probe can discover services.
        service_names = (
            vllm_engine_pb2.DESCRIPTOR.services_by_name["VllmEngine"].full_name,
            reflection.SERVICE_NAME,
        )
        reflection.enable_server_reflection(service_names, server)

        # Port zero requests a free ephemeral port from the operating system.
        port = server.add_insecure_port(f"{self._server_address}:0")
        await server.start()

        # Keep a reference to the server object so it is not garbage-collected
        # while the process is alive.
        self._grpc_server = server

        psrl_logger.info(
            "gRPC server started on %s:%d (replica=%d, node_rank=%d)",
            self._server_address,
            port,
            self.get_replica_idx(),
            self.node_rank,
        )
        return port

    def _grpc_health_probe_target(self) -> str:
        host = self._server_address
        if host in ("0.0.0.0", "::", "[::]"):
            host = "127.0.0.1"
        return f"{host}:{self._server_port}"

    async def _probe_grpc_health_once(self, rpc_timeout_s: float = 5.0) -> bool:
        channel = grpc.aio.insecure_channel(
            self._grpc_health_probe_target(),
            options=[
                ("grpc.max_send_message_length", -1),
                ("grpc.max_receive_message_length", -1),
            ],
        )
        try:
            stub = vllm_engine_pb2_grpc.VllmEngineStub(channel)
            response = await asyncio.wait_for(
                stub.HealthCheck(vllm_engine_pb2.HealthCheckRequest()),
                timeout=rpc_timeout_s,
            )
            return bool(response.healthy)
        finally:
            await channel.close()

    async def _wait_for_grpc_servicer_ready(self) -> None:
        rollout_gateway_cfg = self.psrl_config.rollout_gateway
        timeout_s = float(getattr(rollout_gateway_cfg, "grpc_registration_health_timeout_s", 300))
        poll_interval_s = float(getattr(rollout_gateway_cfg, "grpc_registration_health_poll_interval_s", 1.0))
        rpc_timeout_s = float(getattr(rollout_gateway_cfg, "grpc_registration_health_rpc_timeout_s", 5.0))

        if self.grpc_servicer is None or self._server_port is None:
            raise RuntimeError("gRPC servicer is not initialized")

        deadline = time.monotonic() + timeout_s
        attempt = 0
        last_error = "unknown"
        while time.monotonic() < deadline:
            attempt += 1
            try:
                if await self._probe_grpc_health_once(rpc_timeout_s=rpc_timeout_s):
                    psrl_logger.info(
                        "gRPC servicer ready for gateway registration: replica=%s target=%s attempt=%d",
                        self.get_replica_idx(),
                        self._grpc_health_probe_target(),
                        attempt,
                    )
                    return
                last_error = "HealthCheck returned healthy=false"
            except Exception as exc:
                last_error = str(exc)

            psrl_logger.debug(
                "Waiting for gRPC servicer before gateway registration: replica=%s target=%s attempt=%d error=%s",
                self.get_replica_idx(),
                self._grpc_health_probe_target(),
                attempt,
                last_error,
            )
            await asyncio.sleep(poll_interval_s)

        raise TimeoutError(
            f"gRPC servicer not ready after {timeout_s:.0f}s "
            f"(replica={self.get_replica_idx()}, target={self._grpc_health_probe_target()}): {last_error}"
        )

    # AGENT(VERL): PSRL-specific async methods for server control and coordination.
    # We add `data_parallel_rank` parameters to these methods to support DP-aware control in PSRL.

    async def is_sleeping(self) -> bool:
        return await self.engine.engine_core.call_utility_async("psrl_is_memory_sleeping")

    async def get_engine_runtime_snapshots(
        self,
    ) -> dict[int, dict]:
        """
        Query scheduler state even when idle engines produce no iteration outputs.
        """
        return await self.engine.engine_core.psrl_get_runtime_snapshots_async()

    @property
    def _requires_cache_barrier(self) -> bool:
        manager = getattr(self, "kv_cache_manager", None)
        return manager is not None and manager.requires_barrier is True

    @contextmanager
    def _cache_operation(self):
        """Permit nested calls in the owning task, never a concurrent memory or weight transition."""
        if not self._requires_cache_barrier:
            yield False
            return
        task = asyncio.current_task()
        if self._cache_owner is task:
            yield False
            return
        if self._cache_owner is not None:
            raise RuntimeError("Cannot overlap invalidation with another weight or cache operation.")
        self._cache_owner = task
        try:
            yield True
        finally:
            self._cache_owner = None

    def _require_generation_ready(self) -> None:
        if self._requires_cache_barrier:
            self.kv_cache_manager.require_healthy()
            if self._sleep_level is not None or not self._weights_ready:
                raise RuntimeError("Generation requires awake memory and successfully loaded weights.")

    @contextmanager
    def _abort_parked_requests_on_error(self):
        """
        Let parked requests retry elsewhere if a memory transition fails or is cancelled.
        """
        try:
            yield
        except BaseException:
            self.grpc_servicer.fail_generation_admission()
            raise

    async def sleep(self, level: int, force: bool = False):
        reward_model = self._is_reward_model()
        if reward_model:
            await self.close_grpc_generate_admission()
        if self._requires_cache_barrier:
            # Profiling with fixed weights skips both CPU and NIXL weight writes.
            if level == 2 and self.psrl_config.profile.fix_weight:
                raise ValueError("Level 2 sleep requires weight reloads. Disable psrl.profile.fix_weight.")
            # Native sleep clears the connector without returning its ACK.
            if level == 1 and self.psrl_config.tms.range == "all" and not self._tms_weights_cpu_backup_enabled():
                raise ValueError("Use level 2 sleep with TMS and no weight backup.")
            with self._cache_operation():
                if not force and (self._sync_paused or self._sleep_level is not None):
                    raise RuntimeError("Cannot sleep a paused or sleeping cache.")
                self.grpc_servicer.pause_generation_admission()
                with self._abort_parked_requests_on_error():
                    await self.close_grpc_generate_admission()
                    await self.pause_generation(clear_cache=False)
                    await self.kv_cache_manager.reset_caches(reset_connector=False)
                    if level == 2:
                        self._weights_ready = False
                    if level > 0:
                        await self.engine.engine_core.call_utility_async("psrl_sleep_memory", level)
                    self._sleep_level = level
                    self._sync_paused = False
                    self._finish_sleep(level)
            return

        if force:
            await self.pause_generation(clear_cache=False)
            await self.engine.engine_core.call_utility_async("psrl_sleep_memory", level)
        else:
            await self.engine.sleep(level, mode="abort")
        self._finish_sleep(level)

    def _finish_sleep(self, level: int) -> None:
        if level == 2 and not self._is_reward_model():
            # Released weights cannot satisfy a subsequent version check.
            self.curr_rollout_instance_model_version = [-1] * self.get_instance_num()
        if self.psrl_config.tms.range in ["rollout", "all"]:
            # NOTE(linsh): TMS requires an explicit aggressive cache clear.
            aggressive_empty_cache(force_sync=True)

    async def wake_up(self):
        if self._is_reward_model():
            await self.close_grpc_generate_admission()
            await self.engine.engine_core.call_utility_async("psrl_wake_up_memory", ["weights"])
            await self._load_reward_weights_from_cpu_cache()
            # TMSBackend resumes the graph region implicitly.
            await self.engine.engine_core.call_utility_async("psrl_wake_up_memory", ["kv_cache"])
            await self.engine.resume_generation()
            await self.open_grpc_generate_admission()
            return

        if self._requires_cache_barrier:
            with self._cache_operation(), self._abort_parked_requests_on_error():
                self.kv_cache_manager.require_healthy()
                level = self._sleep_level
                if level is None:
                    return
                if level > 0:
                    await self.engine.engine_core.call_utility_async("psrl_wake_up_memory", ["weights", "kv_cache"])
                self._sleep_level = None
                if self._weights_ready:
                    await self.resume_after_sync()
            return

        # TMSBackend resumes the graph region implicitly, so omit "graph" here.
        await self.engine.wake_up(tags=["weights", "kv_cache"])

    @asynccontextmanager
    async def _cache_barrier(self):
        """Own admission for standalone operations and respect a coordinator's existing pause."""
        with self._cache_operation() as outermost:
            if not outermost:
                yield
                return
            self.kv_cache_manager.require_healthy()
            if self._sleep_level is not None:
                raise RuntimeError("Wake cache memory before a weight or cache operation.")
            owns_pause = not self._sync_paused
            try:
                if owns_pause:
                    await self.pause_for_sync()
                yield
                if owns_pause and self._weights_ready:
                    await self.resume_after_sync()
            except BaseException:
                if owns_pause:
                    self.grpc_servicer.fail_generation_admission()
                raise
            finally:
                if owns_pause:
                    self._sync_paused = False

    async def clear_kv_cache(self, *, weight_update: bool = False):
        async with self._cache_barrier():
            await self._assert_kv_cache_manager().reset_caches(weight_update=weight_update)
            if weight_update and self._lmcache_nodes:
                await self._wait_for_lmcache_nodes(
                    [node.reset_headless_lmcache.remote() for node in self._lmcache_nodes],
                    self._timeout,
                )

    async def reset_headless_lmcache(self) -> None:
        """
        Apply the weight update policy to the node's MP server after the shared engine reset.
        """
        manager = self.kv_cache_manager
        if self.node_rank == 0 or manager is None or not manager.enabled:
            raise RuntimeError("Expected a headless LMCache node.")
        await manager.backend.after_weight_update()

    async def release_kv_cache(self):
        if self._requires_cache_barrier:
            raise RuntimeError("Use PSRL sleep and wake for cache memory transitions.")
        await super().release_kv_cache()

    async def resume_kv_cache(self):
        if self._requires_cache_barrier:
            raise RuntimeError("Use PSRL sleep and wake for cache memory transitions.")
        await super().resume_kv_cache()

    async def pause_generation(
        self,
        mode: PauseMode = "abort",
        wait_for_inflight_requests: bool = False,
        clear_cache: bool = True,
    ):
        if self._requires_cache_barrier:
            if mode == "keep":
                raise ValueError("Cache invalidation requires aborting or draining current requests.")
            timeout = self.kv_cache_manager.drain_timeout_s
            await asyncio.wait_for(
                self.engine.pause_generation(
                    mode=mode, wait_for_inflight_requests=wait_for_inflight_requests, clear_cache=False
                ),
                timeout,
            )
            if clear_cache:
                await self.kv_cache_manager.reset_caches()
            return
        await self.engine.pause_generation(
            mode=mode,
            wait_for_inflight_requests=wait_for_inflight_requests,
            clear_cache=clear_cache,
        )

    async def resume_generation(self):
        self._require_generation_ready()
        await self.engine.resume_generation()

    async def close_grpc_generate_admission(self):
        if self._requires_cache_barrier:
            await asyncio.wait_for(
                self.grpc_servicer.close_generate_admission(), self.kv_cache_manager.drain_timeout_s
            )
        else:
            await self.grpc_servicer.close_generate_admission()

    async def open_grpc_generate_admission(self):
        self._require_generation_ready()
        await self.grpc_servicer.open_generate_admission()

    async def pause_for_sync(self):
        with self._cache_operation():
            # Park new requests before waiting for requests already in the engine.
            self.grpc_servicer.pause_generation_admission()
            await self.close_grpc_generate_admission()
            await self.pause_generation(clear_cache=False)
            if self._requires_cache_barrier:
                await self.kv_cache_manager.drain()
                self._sync_paused = True
            psrl_logger.info(f"Generation paused for parameter server sync: replica={self.get_replica_idx()}.")

    async def resume_after_sync(self):
        with self._cache_operation():
            # Resume the engine before waking parked requests.
            await self.resume_generation()
            await self.open_grpc_generate_admission()
            self.grpc_servicer.resume_generation_admission()
            self._sync_paused = False
            psrl_logger.info(f"Generation resumed on replica {self.get_replica_idx()}")

    async def fail_sync(self):
        try:
            await self.close_grpc_generate_admission()
            await self.pause_generation(clear_cache=False)
        finally:
            self._sync_paused = False
            self.grpc_servicer.fail_generation_admission()

    async def wait_for_requests_to_drain(self):
        await self.engine.wait_for_requests_to_drain()

    async def abort_all_requests(self, reset_prefix_cache: bool = False) -> dict[str, Any]:
        """
        Abort all ongoing requests asynchronously.

        This method is used to abort all requests, typically during shutdown or
        when a global interruption is needed.

        Returns:
            The number of requests that were aborted.
        """
        # AGENT(VERL): the implementation is different from verl, skip when bump dependency.

        request_states_snapshot = list(self.engine.output_processor.request_states.items())
        request_ids = [req_id for req_id, _ in request_states_snapshot]
        if not request_ids:
            return {"aborted_count": 0, "request_ids": []}

        await self.engine.abort(request_ids, internal=True)

        # Try to reset prefix cache to ensure clean state
        if reset_prefix_cache:
            await self.clear_kv_cache()

        return {"aborted_count": len(request_ids), "request_ids": request_ids}

    async def abort_requests(self, request_ids: list[str]) -> int:
        """
        Abort specific requests by their IDs asynchronously.

        This method aborts only the specified requests, allowing selective
        interruption based on staleness or other criteria.

        Args:
            request_ids: List of request IDs to abort
        Returns:
            The number of requests that were aborted.
        """
        internal_ids = [rid for rid in request_ids if rid in self.engine.output_processor.request_states]
        external_ids = [rid for rid in request_ids if rid not in self.engine.output_processor.request_states]
        count = await self.engine.abort(internal_ids, internal=True) if internal_ids else 0
        if external_ids:
            count += await self.engine.abort(external_ids)
        return count

    def get_external_request_id(self, internal_id: str) -> str | None:
        """Resolve a scheduler identity through the live output processor state."""
        state = self.engine.output_processor.request_states.get(internal_id)
        return state.external_req_id if state is not None else None

    def get_replica_idx(self) -> int:
        return self.gen_interface.rollout_replica_idx

    def get_instance_num(self) -> int:
        return len(self.engine.engine_core.engine_ranks_managed)

    def get_active_task_num(self, data_parallel_rank: int) -> int:
        return self.active_task_num.get(data_parallel_rank, 0)

    async def register_rollout_instances_to_ps(self):
        if self.gen_interface.ps_manager_handle is None:
            return  # reward model: no PS instance registration
        if hasattr(self, "_is_rollout_instance_registered"):
            return
        rollout_instance_ids = [(self.base_worker_id, i) for i in range(self.get_instance_num())]
        await self.gen_interface.ps_manager_handle.register_rollout_instance.remote(rollout_instance_ids)
        self.curr_rollout_instance_model_version = [0] * self.get_instance_num()
        self._is_rollout_instance_registered = True

    async def register_server_to_gateway(
        self,
        gateway_url: str,
        model_id: str,
    ) -> str | None:
        if self.node_rank != 0:
            return None
        await self._wait_for_grpc_servicer_ready()
        total_kv_tokens = await self.get_total_kv_cache_tokens()
        # Register to rollout gateway
        gateway_url = gateway_url.rstrip("/")
        if self._gateway_client is None or self._gateway_client.closed:
            connector = aiohttp.TCPConnector(
                limit=self._max_connections,
                limit_per_host=self._max_connections,
                ttl_dns_cache=300,
                enable_cleanup_closed=True,
            )
            timeout = aiohttp.ClientTimeout(total=self._timeout)
            self._gateway_client = aiohttp.ClientSession(connector=connector, timeout=timeout)

        manager = self.kv_cache_manager
        payload = build_worker_registration_payload(
            url=f"grpc://{self._server_address}:{self._server_port}",
            model_id=model_id,
            role=self.gen_interface.role,
            fuse_rollout_with_validate=self.psrl_config.fuse_rollout_with_validate,
            max_model_len=total_kv_tokens,
            dp_size=self.config.data_parallel_size,
            tp_size=self.config.tensor_model_parallel_size,
            pp_size=self.config.pipeline_model_parallel_size,
            worker_id=str(self.get_replica_idx()),
            lmcache_instance_id=manager.config.lmcache_instance_id
            if manager is not None and manager.enabled
            else None,
        )

        try:
            async with self._gateway_client.post(f"{gateway_url}/workers", json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json(content_type=None)
            worker_id = data.get("worker_id")
            if not worker_id:
                raise ValueError(f"Missing worker_id in gateway response: {data}")

            self.base_worker_id = worker_id
            psrl_logger.info(
                "Registered rollout server to gateway: replica=%s, worker_id=%s, addr=%s",
                self.get_replica_idx(),
                worker_id,
                self._server_address,
            )
            return worker_id
        except Exception as e:
            psrl_logger.error(
                "Failed to register server to gateway at %s: %s",
                gateway_url,
                e,
            )
            raise

    def _log_active_count(self, count: int) -> None:
        psrl_logger.debug(f"Active tasks: {count}")
        if count % self.log_active_tasks_interval == 0 and self.avg_max_active_tasks_len:
            log_single_event(
                f"Active tasks: {count} ({count / self.avg_max_active_tasks_len * 100:.2f}%)",
                psrl_logger,
                event_type=EventType.OTHER,
            )

    @contextmanager
    def _active_task(self, rank: int):
        """Track one engine request and the busy interval shared by concurrent requests on this rank."""
        versions = self.curr_rollout_instance_model_version
        label = f"Generate with model version {versions[rank]}" if versions is not None else "Generate"
        count = self.get_active_task_num(rank) + 1
        if count == 1:
            self._active_since[rank] = time.monotonic()
            log_begin_event(label, psrl_logger, event_type=EventType.GEN)
        self.active_task_num[rank] = count
        try:
            self._log_active_count(count)
            yield
        finally:
            self.active_task_num[rank] -= 1
            if self.active_task_num[rank] == 0:
                duration = time.monotonic() - self._active_since.pop(rank)
                log_end_event(label, psrl_logger, event_type=EventType.GEN, duration=duration)
            self._log_active_count(self.active_task_num[rank])

    @_with_generation_admission
    async def generate(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
        audio_data: list[Any] | None = None,
        priority: int = 0,
        data_parallel_rank: int = 0,
        version_tag: int | None = None,
        is_validate: bool = False,
    ) -> TokenOutput | None:
        """Generate sequence with token-in-token-out."""
        # NOTE(linsh): Route pooling models through the encoding path.
        if self.is_pooling_model:
            return await self._encode_internal(
                prompt_ids=prompt_ids,
                request_id=request_id,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                data_parallel_rank=data_parallel_rank,
                version_tag=version_tag,
                is_validate=is_validate,
            )

        curr_rollout_instance_model_version = self.curr_rollout_instance_model_version[data_parallel_rank]
        if version_tag is None:
            version_tag = curr_rollout_instance_model_version
        # The router should guarantee the request is assigned to a rollout instance
        # that can directly generate with the needed model version.
        assert version_tag <= curr_rollout_instance_model_version, (
            f"Model version requirement exceeds rollout version: required={version_tag}, "
            f"current={curr_rollout_instance_model_version}."
        )

        # All the partial rollout requests (with version tag less than the current rollout
        # instance model version) should be updated to the current rollout instance model version
        if version_tag < curr_rollout_instance_model_version:
            psrl_logger.debug(
                f"Updating request model version: request_id={request_id!r}, "
                f"required={version_tag}, current={curr_rollout_instance_model_version}."
            )
            version_tag = curr_rollout_instance_model_version
            # Update version tag in staleness inventory
            if self.gen_interface.ps_manager_handle is not None:
                await self.gen_interface.ps_manager_handle.update_request_version_tag.remote(
                    request_id, version_tag, is_validate
                )

        rollout_instance_id = (self.base_worker_id, data_parallel_rank)
        # Update the request status to ROLLOUT_RUNNING.
        # Reward model path (ps_manager_handle is None): skip status tracking and always continue.
        if self.gen_interface.ps_manager_handle is not None:
            update_status_success = await self.gen_interface.ps_manager_handle.update_request_status.remote(
                request_id,
                PSRL_RequestStatus.ROLLOUT_RUNNING,
                rollout_instance_id=rollout_instance_id,
                model_version=version_tag,
                is_validate=is_validate,
            )

            if not update_status_success:
                return None

        # Calculate the maximum possible new tokens based on available context space
        # This serves as a safety upper bound
        max_possible_tokens = self.config.max_model_len - len(prompt_ids)
        if max_possible_tokens < 0:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) exceeds the model's maximum context length "
                f"({self.config.max_model_len})."
            )

        # Determine max_tokens from sampling_params or use configured response_length as default
        if "max_tokens" in sampling_params:
            max_tokens = sampling_params.pop("max_tokens")
        elif "max_new_tokens" in sampling_params:
            # support sglang-style 'max_new_tokens' param
            max_tokens = sampling_params.pop("max_new_tokens")
        else:
            # Default to a calculation that considers configured lengths
            max_tokens = min(
                self.config.response_length, self.config.response_length + self.config.prompt_length - len(prompt_ids)
            )

        # Clamp max_tokens to the valid range [0, max_possible_tokens]
        max_tokens = max(0, min(max_tokens, max_possible_tokens))

        assert max_tokens <= max_possible_tokens, (
            f"max_tokens={max_tokens} exceeds available context space={max_possible_tokens}."
        )
        sampling_params = SamplingParams(max_tokens=max_tokens, **sampling_params)
        prompt_ids = qwen2_5_vl_dedup_image_tokens(prompt_ids, self.model_config.processor)
        multi_modal_data = {}
        if image_data is not None:
            multi_modal_data["image"] = image_data
        if video_data is not None:
            multi_modal_data["video"] = video_data
        if audio_data is not None:
            multi_modal_data["audio"] = audio_data

        prompt_kwargs = {"prompt_token_ids": prompt_ids, "multi_modal_data": multi_modal_data}
        prompt = TokensPrompt(**prompt_kwargs)

        # Add lora request
        lora_request = None
        if self.lora_as_adapter:
            # Make sure we also check that the lora is already loaded in the engine
            lora_loaded = VLLM_LORA_INT_ID in await self.engine.list_loras()
            if lora_loaded:
                lora_request = LoRARequest(
                    lora_name=VLLM_LORA_NAME, lora_int_id=VLLM_LORA_INT_ID, lora_path=VLLM_LORA_PATH
                )

        #### Generation ####

        if self.kv_cache_manager is not None:
            self.kv_cache_manager.tag_request(sampling_params)
        generator = self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
            data_parallel_rank=data_parallel_rank,
        )
        final_res: RequestOutput | None = None
        with self._active_task(data_parallel_rank):
            async for output in generator:
                final_res = output
        assert final_res is not None, "Generation completed without a final response."

        token_ids = final_res.outputs[0].token_ids
        log_probs = None
        if sampling_params.logprobs is not None:
            log_probs = [logprobs[token_ids[i]].logprob for i, logprobs in enumerate(final_res.outputs[0].logprobs)]

        routed_experts = None
        if self.config.enable_rollout_routing_replay:
            routed_experts = final_res.outputs[0].routed_experts

        # Determine stop reason from finish_reason
        interrupted = False
        finish_reason = final_res.outputs[0].finish_reason
        if finish_reason == "abort":
            stop_reason = "aborted"
            interrupted = True
        elif finish_reason in ("stop", "length"):
            stop_reason = "completed"
        else:
            stop_reason = finish_reason  # for more stop reason in the future

        # Update the request status
        if interrupted:
            update_status = PSRL_RequestStatus.ROLLOUT_INTERRUPTED
        else:
            update_status = PSRL_RequestStatus.ROLLOUT_COMPLETED

        if self.gen_interface.ps_manager_handle is not None:
            update_status_success = await self.gen_interface.ps_manager_handle.update_request_status.remote(
                request_id,
                update_status,
                is_validate=is_validate,
            )
            if not update_status_success:
                return None

        num_preempted = None

        if hasattr(final_res.outputs[0], "num_preempted"):
            num_preempted = final_res.outputs[0].num_preempted

        multi_modal_data = {
            k: v for k, v in (("images", image_data), ("videos", video_data), ("audios", audio_data)) if v is not None
        }
        if not multi_modal_data:
            multi_modal_data = None

        return TokenOutput(
            prompt_ids=prompt_ids,
            response_ids=token_ids,
            response_mask=[1] * len(token_ids),
            response_log_probs=log_probs,
            routed_experts=routed_experts,
            multi_modal_data=multi_modal_data,
            stop_reason=stop_reason,
            num_preempted=num_preempted,
            interrupted=interrupted,
            update_status=update_status,
            rollout_instance_id=rollout_instance_id,
        )

    async def _encode_internal(
        self,
        prompt_ids: list[int],
        request_id: str,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
        audio_data: list[Any] | None = None,
        data_parallel_rank: int = 0,
        version_tag: int | None = None,
        is_validate: bool = False,
    ) -> TokenOutput | None:
        """
        Run pooling inference and return its output.

        Pooling completes in one forward pass, so it cannot be preempted and
        always returns `interrupted=False`.

        Args:
            prompt_ids (list[int]): Input token IDs.
            request_id (str): Unique request identifier.
            data_parallel_rank (int): DP rank to route the request to.
            version_tag (int | None): Model version required for this request.
            is_validate (bool): Whether this request is for validation.

        Returns:
            TokenOutput | None: Pooling result, or None if the request was aborted
            by the PS manager before processing.
        """
        assert self.is_pooling_model, "_encode_internal must only be called when is_pooling_model is True."
        assert self.pooling_params is not None, (
            "pooling_params must be initialized before calling _encode_internal. Ensure run_server() has completed."
        )

        rollout_instance_id = (self.base_worker_id, data_parallel_rank)
        # Update the request status to ROLLOUT_RUNNING.
        if self.gen_interface.ps_manager_handle is not None:
            update_status_success = await self.gen_interface.ps_manager_handle.update_request_status.remote(
                request_id,
                PSRL_RequestStatus.ROLLOUT_RUNNING,
                rollout_instance_id=rollout_instance_id,
                model_version=version_tag,
                is_validate=is_validate,
            )
            if not update_status_success:
                return None

        prompt_ids = qwen2_5_vl_dedup_image_tokens(prompt_ids, self.model_config.processor)
        multi_modal_data = {}
        if image_data is not None:
            multi_modal_data["image"] = image_data
        if video_data is not None:
            multi_modal_data["video"] = video_data
        if audio_data is not None:
            multi_modal_data["audio"] = audio_data

        prompt_kwargs = {"prompt_token_ids": prompt_ids, "multi_modal_data": multi_modal_data}
        prompt = TokensPrompt(**prompt_kwargs)

        # Run the pooling forward pass.
        generator = self.engine.encode(
            prompt=prompt,
            pooling_params=self.pooling_params,
            request_id=request_id,
            data_parallel_rank=data_parallel_rank,
        )
        final_res: PoolingRequestOutput | None = None
        with self._active_task(data_parallel_rank):
            async for output in generator:
                final_res = output
        assert final_res is not None, f"Pooling engine returned no output for request {request_id}."

        pooling_output = final_res.outputs.data  # torch.Tensor

        # Pooling requests are non-interruptible by design.
        update_status = PSRL_RequestStatus.ROLLOUT_COMPLETED
        if self.gen_interface.ps_manager_handle is not None:
            update_status_success = await self.gen_interface.ps_manager_handle.update_request_status.remote(
                request_id,
                update_status,
                is_validate=is_validate,
            )
            if not update_status_success:
                return None

        multi_modal_data = {
            k: v for k, v in (("images", image_data), ("videos", video_data), ("audios", audio_data)) if v is not None
        }
        if not multi_modal_data:
            multi_modal_data = None

        return TokenOutput(
            prompt_ids=prompt_ids,
            response_ids=[],
            response_mask=[],
            pooling_output=pooling_output,
            multi_modal_data=multi_modal_data,
            stop_reason="completed",
            interrupted=False,
            update_status=update_status,
            rollout_instance_id=rollout_instance_id,
        )

    ###### NIXL Integration ######

    async def init_nixl_client(self):
        await self._is_init_model.wait()
        if self._is_init_nixl_client.is_set():
            return
        await self.collective_rpc(
            method="init_nixl_client",
            args=(
                self.psrl_config.nixl,
                self.get_replica_idx(),
                self.psrl_config.logging_path,
            ),
        )

        self._is_init_nixl_client.set()

    async def nixl_convert_params(self):
        await self._is_init_model.wait()
        await self.collective_rpc(
            method="nixl_convert_params",
            args=(self.model_config,),
        )

    async def nixl_protocol(self, mode: str = "full"):
        await self._is_init_model.wait()
        await self._is_init_nixl_client.wait()
        await self.collective_rpc(
            method="nixl_protocol",
            args=(self.model_config, mode),
        )

    async def nixl_wake_up(self):
        await self._is_init_nixl_client.wait()
        await self.wake_up()
        await self.collective_rpc(method="nixl_register_after_wake_up")

    async def nixl_sleep(self, level: int, force: bool = False):
        await self._is_init_nixl_client.wait()
        # Deregister while the current physical pages are still mapped. The
        # subsequent sleep may unmap or release those pages.
        await self.collective_rpc(method="nixl_deregister")
        await self.sleep(level, force=force)

    async def nixl_get_local_client_info(self) -> list[ClientInfoUpdates]:
        """
        Export current NIXL descriptors from every inference worker.
        """
        await self._is_init_nixl_client.wait()
        return await self.collective_rpc(method="nixl_get_local_client_info")

    async def nixl_update_client_infos(self, updates: ClientInfoUpdates) -> None:
        """
        Acknowledge a metadata update after every inference worker installs it.
        """
        await self._is_init_nixl_client.wait()
        await self.collective_rpc(
            method="nixl_update_client_infos",
            args=(updates,),
        )

    ###### KV Cache Management ######

    def _assert_kv_cache_manager(self) -> KVCacheManager:
        assert self.kv_cache_manager is not None, "KVCacheManager is not initialized. Call launch_server() first."
        assert self.kv_cache_manager.is_attached, (
            "KVCacheManager engine is not attached. Call launch_server() before KV cache operations."
        )
        return self.kv_cache_manager

    async def kv_pin(self, tokens: list[int], targets: list[str]) -> bool:
        """Pin the cached prefix blocks/chunks for `tokens`."""
        return await self._assert_kv_cache_manager().pin(tokens, targets)

    async def kv_unpin(self, tokens: list[int], targets: list[str]) -> bool:
        """Unpin the cached prefix blocks/chunks for `tokens`."""
        return await self._assert_kv_cache_manager().unpin(tokens, targets)

    def kv_set_current_version(self, version: int) -> None:
        """
        Commit this replica's actual model version for KV cache tagging.

        The version is written locally only after this replica has completed its
        weight pull. This keeps LMCache tags aligned with the weights that produced
        the KV tensors and avoids advancing unrelated replicas.

        Args:
            version (int): The new model version number.
        """
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.set_current_version(version)

    ###### Weights Update ######

    async def sync_with_ps(self, ps_version: int, pause_generation: bool = False) -> int:
        """Synchronize a directly controlled server and return the version it loaded."""
        if not pause_generation:
            return await self.pull_model_for_sync(ps_version)
        try:
            await self.pause_for_sync()
            version = await self.pull_model_for_sync(ps_version)
            await self.resume_after_sync()
            return version
        except BaseException:
            await self.fail_sync()
            raise

    async def pull_model_for_sync(self, ps_version: int) -> int:
        async with self._cache_barrier():
            try:
                return await self._pull_model_for_sync(ps_version)
            except BaseException:
                if self._requires_cache_barrier:
                    self._weights_ready = False
                raise

    async def _pull_model_for_sync(self, ps_version: int) -> int:
        data_parallel_ranks = range(self.get_instance_num())
        data_parallel_rank = 0  # take dp 0 as representative for the replica

        can_reuse = not self._requires_cache_barrier or self._weights_ready
        if can_reuse and self.curr_rollout_instance_model_version[data_parallel_rank] >= ps_version:
            curr_model_version = self.curr_rollout_instance_model_version[data_parallel_rank]
            self.kv_set_current_version(curr_model_version)
            return curr_model_version

        async with shared_pull_model_context_async(self.gen_interface.ps_manager_handle):
            with log_dual_events("Pull model (partial rollout)", psrl_logger, event_type=EventType.PULL):
                await self.pull_model()

        curr_model_version = await self.gen_interface.ps_manager_handle.get_rollout_instance_model_version.remote(
            (self.base_worker_id, data_parallel_rank)
        )
        assert curr_model_version >= ps_version, (
            f"Pulled model version is stale: current={curr_model_version}, required={ps_version}."
        )
        for dp_rank in data_parallel_ranks:
            self.curr_rollout_instance_model_version[dp_rank] = curr_model_version
        self.kv_set_current_version(curr_model_version)

        if curr_model_version > ps_version:
            psrl_logger.warning(
                f"Actual model version after pull (partial rollout) is "
                f"{curr_model_version}, "
                f"which is higher than the required PS version {ps_version}."
            )
        if self.stat_collector is not None:
            for dp_rank in data_parallel_ranks:
                self.stat_collector.record_model_version_update(
                    self.curr_rollout_instance_model_version[data_parallel_rank], dp_rank
                )
        return curr_model_version

    async def pull_model(self):
        async with self._cache_barrier():
            if self._requires_cache_barrier:
                self._weights_ready = False
            await self._load_and_invalidate()
            if self._requires_cache_barrier:
                self._weights_ready = True

    async def _load_and_invalidate(self):
        if self.psrl_config.ps_mode == "cpu" or self.psrl_config.ps_mode == "cpu_ref":
            await self.ray_pull_model()
        elif self.psrl_config.ps_mode == "nixl_cpu" or self.psrl_config.ps_mode == "nixl_gpu":
            await self.nixl_pull_model()
        else:
            raise NotImplementedError(f"PSRL does not support PS mode '{self.psrl_config.ps_mode}' yet.")
        # Post-load transforms are non-idempotent, so only process freshly written weights.
        if not self.psrl_config.profile.fix_weight:
            await self.collective_rpc(method="finalize_weight_loading")
        if self.psrl_config.ps_mode in ("nixl_cpu", "nixl_gpu"):
            pulled_instance_ids = [
                (self.base_worker_id, data_parallel_rank) for data_parallel_rank in range(self.get_instance_num())
            ]
            await self.gen_interface.ps_manager_handle.pull_model_state_dict_nixl.remote(pulled_instance_ids)
        await self.clear_kv_cache(weight_update=True)

    async def nixl_pull_model(self) -> None:
        assert self.gen_interface.ps_manager_handle is not None, "nixl_pull_model requires a PS manager handle"
        assert self.psrl_config.ps_mode == "nixl_cpu" or self.psrl_config.ps_mode == "nixl_gpu", (
            "nixl_pull_model should only be used in 'nixl_cpu' or 'nixl_gpu' mode."
        )
        ps_manager_handle = self.gen_interface.ps_manager_handle
        if self._cached_ps_nixl_agent_names is None:
            self._cached_ps_nixl_agent_names = await ps_manager_handle.get_ps_nixl_agent_names.remote()
        if self._cached_ps_nixl_gen_storage_client_names is None:
            self._cached_ps_nixl_gen_storage_client_names = (
                await ps_manager_handle.get_ps_nixl_gen_storage_client_names.remote()
            )
        if not self.psrl_config.profile.fix_weight:
            await self.engine.collective_rpc(
                "nixl_pull_model_core",
                args=(
                    self._cached_ps_nixl_agent_names,
                    self._cached_ps_nixl_gen_storage_client_names,
                ),
            )
        psrl_logger.info("NIXL pull model done.")

    async def ray_pull_model(self) -> None:
        assert self.gen_interface.ps_manager_handle is not None, "ray_pull_model requires a PS manager handle"
        ps_manager_handle = self.gen_interface.ps_manager_handle

        if self.psrl_config.ps_mode == "cpu" or self.psrl_config.ps_mode == "cpu_ref":
            data_parallel_ranks = range(self.get_instance_num())
            rollout_instance_ids = [(self.base_worker_id, dp_rank) for dp_rank in data_parallel_ranks]

            if self.psrl_config.ps_mode == "cpu":
                # In 'cpu' mode, pull the full state dict (PS worker will block on transfer)
                model_state_dict_cpu = await ps_manager_handle.pull_model_state_dict_cpu.remote(rollout_instance_ids)
            elif self.psrl_config.ps_mode == "cpu_ref":
                # In 'cpu_ref' mode, get the object_ref and await it (PS worker is non-blocking)
                object_ref = await ps_manager_handle.pull_model_state_dict_cpu_ref.remote(rollout_instance_ids)
                model_state_dict_cpu = (
                    await object_ref
                )  # This blocks until the state dict is available in the object store
            # `load_weights` handles sharding and CPU-to-GPU transfer.
            params_to_load = [
                (
                    name,
                    (reduce_tensor(param.full_tensor()) if isinstance(param, DTensor) else reduce_tensor(param)),
                )
                for name, param in model_state_dict_cpu.items()
            ]
            if not self.psrl_config.profile.fix_weight:
                loaded_params = await self.engine.collective_rpc(
                    "load_weights",
                    args=(params_to_load,),
                )
                if loaded_params is None:
                    raise RuntimeError(f"Worker failed to update weights. Result: {loaded_params}")
        else:
            raise NotImplementedError(f"PSRL GenWorker does not support PS mode '{self.psrl_config.ps_mode}' yet.")

    ###### Utility Methods ######

    async def get_total_kv_cache_tokens(self) -> int:
        await self._is_init_model.wait()
        # All ranks return the same value, so unwrap the first collective result.
        results = await self.engine.collective_rpc(method="get_total_kv_cache_tokens")
        if not results:
            raise RuntimeError("get_total_kv_cache_tokens collective_rpc returned no results")
        return int(results[0])


class PSRL_vLLMReplica(vLLMReplica):
    def __init__(
        self,
        replica_rank: int,
        local_replica_rank: int,
        psrl_config,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gen_interface: GenInterface,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        tag: str = "rollout",
    ):
        super().__init__(replica_rank, config, model_config, gpus_per_node, is_reward_model)

        self.psrl_config = psrl_config
        self.gen_interface = gen_interface
        self.tag = tag

        self.local_replica_rank = local_replica_rank
        self.data_parallel_size = config.data_parallel_size
        self.tensor_parallel_size = config.tensor_model_parallel_size
        self.pipeline_parallel_size = config.pipeline_model_parallel_size

        self.servers: list[ActorHandle] = []
        self.server_class = ray.remote(PSRL_vLLMHttpServer)

    async def init_model(self, worker_group: RayWorkerGroup):
        """Init model by launching vLLM server in each node.

        Args:
            worker_group: RayWorkerGroup, fused workers where training engine(fsdp/megatron) have been initialized.
        """
        self.rollout_mode = RolloutMode.STANDALONE
        self.workers = worker_group.workers[
            self.world_size * self.local_replica_rank : self.world_size * (self.local_replica_rank + 1)
        ]
        await self.launch_servers()

    async def launch_servers(self):
        """Launch http server in each node."""
        # AGENT(VERL): sync with verl's update
        assert len(self.workers) == self.world_size, (
            f"Worker count mismatch: workers={len(self.workers)}, world_size={self.world_size}."
        )

        # get (node_id, CUDA_VISIBLE_DEVICES) of all workers
        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    lambda self: (
                        ray.get_runtime_context().get_node_id(),
                        ray.get_runtime_context().get_accelerator_ids()[get_resource_name()][0],
                    )
                )
                for worker in self.workers
            ]
        )
        worker_cuda_visible_devices = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]
        self.worker_gpu_locations = tuple((node, int(gpu)) for node, gpu in worker_infos)

        # create server actor in each node with node affinity and cuda visible devices
        nnodes, gpus_per_replica_node = self.nnodes, self.gpus_per_replica_node
        for node_rank in range(nnodes):
            workers = self.workers[node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node]
            node_cuda_visible_devices = ",".join(
                worker_cuda_visible_devices[
                    node_rank * gpus_per_replica_node : (node_rank + 1) * gpus_per_replica_node
                ]
            )
            node_id = worker_node_ids[node_rank * gpus_per_replica_node]
            prefix = self._get_server_name_prefix()
            if self.is_reward_model:
                name = f"{prefix}server_reward_{self.replica_rank}_{node_rank}"
            elif self.is_teacher_model:
                name = f"{prefix}server_teacher_{self.replica_rank}_{node_rank}"
            else:
                name = f"{prefix}server_{self.tag}_{self.replica_rank}_{node_rank}"

            # AGENT(VERL): PSRL-specific environment variables.
            env_vars = {
                # Engine subprocesses must find the port scanner in this job's cluster.
                "RAY_ADDRESS": ray.get_runtime_context().gcs_address,
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1",
                # Disaggregated weight synchronization requires disabling NCCL cuMem.
                "NCCL_CUMEM_ENABLE": "0",
                "VLLM_DISABLE_ATTN": "1" if self.config.disable_attn else "0",
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "VLLM_SKIP_P2P_CHECK": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
            }
            role = "reward" if self.is_reward_model else self.gen_interface.role
            env_vars.update(_weight_arena_worker_env(self.psrl_config, role))
            if self.psrl_config.tms.range == "all" or self.psrl_config.tms.enable_nixl:
                # add tms config to rollout workers
                import torch_memory_saver  # noqa: F401

                dynlib_path = os.path.join(
                    os.path.dirname(os.path.dirname(torch_memory_saver.__file__)),
                    "torch_memory_saver_hook_mode_preload.abi3.so",
                )
                assert os.path.exists(dynlib_path), f"Missing LD_PRELOAD shared object: path={dynlib_path!r}."

                vllm_patch_env = ""
                if self.psrl_config.tms.enable_cuda_graph:
                    vllm_patch_env = "TMS:GRAPH"
                elif self.psrl_config.tms.range == "all":
                    vllm_patch_env = "TMS"

                env_vars.update(
                    {
                        "LD_PRELOAD": dynlib_path,
                        "LD_LIBRARY_PATH": prepend_python_library_path(),
                        "TMS_INIT_ENABLE": "0",
                        "TMS_INIT_ENABLE_CPU_BACKUP": "0",
                        "PSRL_VLLM_PATCHES": vllm_patch_env,
                    }
                )

            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env={"env_vars": env_vars},
                name=name,
                max_concurrency=self.config.ray_actor_max_concurrency,
            ).remote(
                psrl_config=self.psrl_config,
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                gpus_per_node=gpus_per_replica_node,
                nnodes=nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
                gen_interface=self.gen_interface,
            )
            self.servers.append(server)

        # launch http server in each node
        master_address, master_port, dp_rpc_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(
                    master_address=master_address,
                    master_port=master_port,
                    dp_rpc_port=dp_rpc_port,
                    headless_servers=self.servers[1:] if rank == 0 else None,
                )
                for rank, server in enumerate(self.servers)
            ]
        )

        # get http server address from first server
        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

        self.servers = [self._server_handle]
        await self._server_handle.is_init_model.remote()
