import argparse
import asyncio
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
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
from vllm.entrypoints.openai.parser.harmony_utils import get_encoding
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
from psrl.utils.kv_cache import KVCacheManager, LMCacheConfig, enable_for_pool
from psrl.utils.logger import (
    DualOutputHandler,
    EventType,
    get_worker_info,
    log_begin_event,
    log_dual_events,
    log_end_event,
    log_single_event,
)
from psrl.utils.nixl.block_fp8 import QuantizationPlan
from psrl.utils.ps_mode import has_ps_data_plane, uses_nixl
from psrl.utils.ray import shared_pull_model_context_async
from psrl.workers.config import RolloutConfig
from psrl.workers.gen.lmcache_kv_events import LMCacheKvEventBridge
from psrl.workers.gen.lmcache_servicer import PSRLVllmEngineServicer
from psrl.workers.gen.smg_adapter import (
    build_worker_registration_payload,
    is_cache_aware_method,
    resolve_lmcache_event_flags,
)
from psrl.workers.gen.stats_collector import DPLBStatCollector
from psrl.workers.gen.utils import DEFAULT_MAX_CONNECTIONS, DEFAULT_TIMEOUT, TokenOutput
from psrl.workers.gen.zmq_queue import ZMQPushQueue
from psrl.workers.ps.request_status_tracker import PSRL_RequestStatus

get_encoding()

psrl_logger = logging.getLogger(__file__)


class _PullDeferred(RuntimeError):
    """A pull must retry after the writer publishes."""


def _deep_gemm_jit_available(min_version: tuple[int, int] = (12, 9)) -> bool:
    """Return whether `nvcc` is available and new enough to JIT-compile DeepGEMM kernels."""
    nvcc = shutil.which("nvcc")
    if nvcc is None and (cuda_home := os.environ.get("CUDA_HOME")):
        candidate = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.exists(candidate):
            nvcc = candidate
    if nvcc is None:
        return False
    try:
        output = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    match = re.search(r"release (\d+)\.(\d+)", output)
    return match is not None and (int(match.group(1)), int(match.group(2))) >= min_version


psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))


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

    if role != "reward" and not uses_nixl(psrl_config.get("ps_mode")):
        raise RuntimeError(f"psrl.nixl.weight_arena for role={role} requires a NIXL ps_mode.")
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

        # Created before vLLM engine init so LMCache env vars and engine args
        # are visible to vLLM, then attached to the live engine in run_server().
        self.kv_cache_manager: KVCacheManager | None = None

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
        """Build ``KVCacheManager`` and start this node's LMCache MP server."""
        lmcache_raw = (
            OmegaConf.to_container(
                self.psrl_config.get("lmcache", OmegaConf.create()),
                resolve=True,
            )
            or {}
        )
        agent_loop = str(getattr(self.config.agent, "default_agent_loop", ""))
        pool_tag = self.gen_interface.role
        if not enable_for_pool(
            lmcache_raw,
            pool_tag,
            is_reward_model=self._is_reward_model(),
            is_teacher_model=pool_tag == "teacher",
            is_single_turn=agent_loop == "generate_only_agent",
        ):
            if lmcache_raw.get("enable", False):
                psrl_logger.info(
                    "[LMCache] Disabled for %s server %s: this pool cannot reuse KV.",
                    pool_tag,
                    self.get_replica_idx(),
                )
            lmcache_raw["enable"] = False

        replica_id = f"psrl_instance_{self.get_replica_idx()}"
        lmcache_instance_id = f"{replica_id}_n{self.node_rank}" if self.nnodes > 1 else replica_id
        lmcache_raw["lmcache_instance_id"] = lmcache_instance_id
        lmcache_raw["replica_id"] = replica_id

        flags = resolve_lmcache_event_flags(self.psrl_config)
        lmcache_raw["enable_kv_events"] = flags.kv_events
        lmcache_raw["coordinator_event_reporting"] = flags.coordinator_reporting
        if lmcache_raw.get("enable_p2p", False) or flags.coordinator_reporting:
            lmcache_raw["coordinator_host"] = lmcache_raw.get("coordinator_host") or str(
                self.psrl_config.get("ps_manager_ip", "127.0.0.1")
            )

        lmcache_cfg = LMCacheConfig(**lmcache_raw)
        if lmcache_cfg.n_servers > 1:
            assert self.config.data_parallel_size == 1, (
                f"lmcache.mp_server_urls splits the replica across {lmcache_cfg.n_servers} servers, which "
                f"LMCacheMPConnector does not support with data_parallel_size="
                f"{self.config.data_parallel_size}."
            )
            assert lmcache_cfg.n_servers == max(1, self.nnodes), (
                f"lmcache.mp_server_urls lists {lmcache_cfg.n_servers} servers but this replica spans "
                f"{self.nnodes} node(s)."
            )
        kv_cache_manager = KVCacheManager(lmcache_cfg)
        if lmcache_cfg.enable:
            await self._start_lmcache_mp_runtime(lmcache_cfg, kv_cache_manager)
        return kv_cache_manager

    def _set_lmcache_geometry(self, vllm_config) -> None:
        """Derive the KV rank fan-out from the vLLM engine config."""
        if self.kv_cache_manager is None or not self.kv_cache_manager.enabled:
            return
        from lmcache.integration.vllm.lmcache_mp_connector import build_parallel_strategy_from_vllm_config

        n_servers = max(1, self.kv_cache_manager.config.n_servers)
        strategy = build_parallel_strategy_from_vllm_config(vllm_config, n_servers)
        self.kv_cache_manager.set_parallel_geometry(self.model_config.path, strategy.kv_world_size)

    async def _start_lmcache_mp_runtime(self, lmcache_cfg: LMCacheConfig, kv_cache_manager: KVCacheManager) -> None:
        """Allocate runtime ports, start the node-local MP server, and attach it."""
        from psrl.utils.common.http_utils import get_host_info
        from psrl.utils.kv_cache.runtime import LMCacheMPRuntime
        from psrl.utils.nixl.port_scanner import get_port_scanner

        _, node_ip = get_host_info()
        port_scanner = get_port_scanner(node_ip)
        wants_events = lmcache_cfg.coordinator_event_reporting
        routable_http = lmcache_cfg.enable_p2p or wants_events
        num_ports = 2 + (1 if lmcache_cfg.enable_p2p else 0)
        ports = ray.get([port_scanner.find_free_port.remote() for _ in range(num_ports)])

        lmcache_cfg.server_host = "127.0.0.1"
        lmcache_cfg.server_port = ports[0]
        lmcache_cfg.http_port = ports[1]
        if routable_http:
            lmcache_cfg.http_host = "0.0.0.0"
            lmcache_cfg.http_advertise_host = node_ip
        if lmcache_cfg.enable_p2p:
            lmcache_cfg.p2p_advertise_host = node_ip
            lmcache_cfg.p2p_transfer_port = ports[2]

        log_path = os.path.join(
            str(self.psrl_config.logging_path),
            f"lmcache_server_{self.get_replica_idx()}_n{self.node_rank}.log",
        )
        runtime = LMCacheMPRuntime(lmcache_cfg)
        await runtime.start(log_path)
        kv_cache_manager.attach_runtime(runtime)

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

        quantization, hf_overrides = self._apply_quantization()
        # Direct-supply transport quantization configures vLLM's block FP8 layout directly,
        # separate from veRL's trainer-side QAT presets.
        quantization_plan = QuantizationPlan.from_config(
            (self.psrl_config.get("nixl") or {}).get("publish_quantization")
        )
        if quantization_plan.is_quantized:
            if quantization_plan.scheme != "fp8":
                raise ValueError(f"Scheme {quantization_plan.scheme!r} has no rollout engine path yet.")
            if quantization or hf_overrides:
                raise ValueError("Direct-supply FP8 cannot be combined with a model quantization_config.")
            num_layers = self.model_config.hf_config.num_hidden_layers
            hf_overrides["quantization_config"] = {
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "quant_method": "fp8",
                "weight_block_size": list(quantization_plan.block),
                "ignored_layers": [f"model.layers.{layer}.mlp.gate" for layer in range(num_layers)],
            }
            quantization = "fp8"
        hf_quantization_config = getattr(self.model_config.hf_config, "quantization_config", None)
        effective_quantization_config = hf_overrides.get("quantization_config") or hf_quantization_config
        from verl.utils.vllm.vllm_quant_utils import set_default_vllm_quantization_backends

        set_default_vllm_quantization_backends(effective_quantization_config, engine_kwargs)
        if quantization_plan.scheme == "fp8" and engine_kwargs.get("linear_backend") == "deep_gemm":
            from vllm.utils.import_utils import has_deep_gemm

            if not has_deep_gemm():
                raise RuntimeError(
                    "Direct-supply FP8 defaults to vLLM's DeepGEMM linear backend, but the "
                    "deep_gemm package is unavailable. Install the pinned DeepGEMM build or set "
                    "the vLLM linear_backend to a supported alternative explicitly."
                )
        if (
            "deep_gemm" in (engine_kwargs.get("linear_backend"), engine_kwargs.get("moe_backend"))
            and not _deep_gemm_jit_available()
        ):
            psrl_logger.warning(
                "DeepGEMM needs NVCC >= 12.9. Falling back to vLLM's own FP8 kernel selection.",
            )
            os.environ["VLLM_USE_DEEP_GEMM"] = "0"
            for option in ("linear_backend", "moe_backend"):
                if engine_kwargs.get(option) == "deep_gemm":
                    engine_kwargs[option] = "auto"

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
            engine_kwargs["cuda_graph_sizes"] = self.config.cudagraph_capture_sizes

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
            "quantization": quantization,
            "hf_overrides": hf_overrides,
            "scheduling_policy": self.config.scheduling_policy,
            "compilation_config": compilation_config,
            # AGENT(VERL): thread runner/task through for pooling model support in PSRL
            "runner": self.config.get("runner", "generate"),
            **engine_kwargs,
        }

        self.kv_cache_manager = await self._build_kv_cache_manager()
        args.update(self.kv_cache_manager.get_engine_kwargs())
        if self.config.get("sampler_distribution", "disabled") != "disabled":
            from psrl.utils.sampler_distribution import SamplerCapture

            width = SamplerCapture.from_rollout_config(self.config).width
            if args["logprobs_mode"] != "processed_logprobs":
                raise ValueError("Sampler distribution capture requires logprobs_mode=processed_logprobs.")
            configured_max = args.get("max_logprobs", width)
            if configured_max != -1 and configured_max < width:
                raise ValueError(f"vLLM max_logprobs must be at least {width} for sampler capture.")
            args["max_logprobs"] = configured_max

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
        self._set_lmcache_geometry(vllm_config)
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
        self.config.max_model_len = vllm_config.model_config.max_model_len

        # Don't keep the dummy data in memory
        await engine_client.reset_mm_cache()
        await engine_client.collective_rpc(
            method="monkey_patch_model", kwargs={"vocab_size": len(self.model_config.tokenizer)}
        )

        if self.replica_rank == 0 and self.node_rank == 0:
            psrl_logger.info(f"Initializing a V1 LLM engine with config: {vllm_config}")

        # AGENT(VERL): use gRPC server instead of HTTP server in PSRL

        self.engine = engine_client
        assert self.kv_cache_manager is not None, "kv_cache_manager must be initialized before engine startup."
        self.kv_cache_manager.attach_engine(engine_client)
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
        lmcache_bridge = None
        if (
            self.kv_cache_manager is not None
            and self.kv_cache_manager.enabled
            and self.kv_cache_manager.config.enable_kv_events
            and is_cache_aware_method(self.psrl_config.rollout_coordination.routing_strategy.method)
        ):
            lmcache_bridge = LMCacheKvEventBridge(
                f"http://127.0.0.1:{self.kv_cache_manager.config.http_port}",
                current_version=lambda: self.kv_cache_manager.current_version,
            )

        servicer = PSRLVllmEngineServicer(
            engine_client,
            start_time,
            preemption_queue=self.preemption_queue,
            kv_cache_manager=self.kv_cache_manager,
            kv_transfer_stats_log_interval_s=stats_log_interval_s,
            enable_kv_event_replay=self.psrl_config.rollout_gateway.enable_kv_event_replay,
            lmcache_bridge=lmcache_bridge,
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

    async def sleep(self, level: int, force: bool = False):
        reward_model = self._is_reward_model()
        if reward_model:
            await self.close_grpc_generate_admission()
        if force:
            await self.pause_generation(clear_cache=False)
            await self.engine.engine_core.call_utility_async("psrl_sleep_memory", level)
        else:
            await self.engine.sleep(level, mode="abort")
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

        # TMSBackend resumes the graph region implicitly, so omit "graph" here.
        await self.engine.wake_up(tags=["weights", "kv_cache"])

    async def clear_kv_cache(self):
        if self.kv_cache_manager is not None and self.kv_cache_manager.is_attached:
            await self.kv_cache_manager.unpin_all_gpu()
        else:
            await self.engine.engine_core.call_utility_async("psrl_unpin_all_gpu")
        await self.engine.reset_prefix_cache(reset_connector=True)
        await self.engine.reset_mm_cache()
        await self.engine.reset_encoder_cache()

    async def pause_generation(
        self,
        mode: PauseMode = "abort",
        wait_for_inflight_requests: bool = False,
        clear_cache: bool = True,
    ):
        await self.engine.pause_generation(
            mode=mode,
            wait_for_inflight_requests=wait_for_inflight_requests,
            clear_cache=clear_cache,
        )

    async def resume_generation(self):
        await self.engine.resume_generation()

    async def close_grpc_generate_admission(self):
        await self.grpc_servicer.close_generate_admission()

    async def open_grpc_generate_admission(self):
        await self.grpc_servicer.open_generate_admission()

    async def pause_for_sync(self):
        # Close the park gate before admission so new requests cannot reach a
        # paused engine.
        self.grpc_servicer.pause_generation_admission()
        await self.close_grpc_generate_admission()
        # KV cache clearing is deferred to pull_model() after weights are updated.
        await self.pause_generation(clear_cache=False)
        psrl_logger.info(f"Generation paused for parameter server sync: replica={self.get_replica_idx()}.")

    async def resume_after_sync(self):
        # Resume the engine before waking parked requests.
        await self.resume_generation()
        await self.open_grpc_generate_admission()
        self.grpc_servicer.resume_generation_admission()
        psrl_logger.info(f"Generation resumed on replica {self.get_replica_idx()}")

    async def fail_sync(self):
        await self.close_grpc_generate_admission()
        await self.pause_generation(clear_cache=False)
        # Failed parked requests must wake and reroute away from the quarantined engine.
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

    def log_active_tasks(self, data_parallel_rank: int, task_added: bool = False, task_done: bool = False):
        """
        Log the active tasks.
        """
        assert task_added ^ task_done, "Exactly one of task_added or task_done must be True"
        psrl_logger.debug(f"Active tasks: {self.active_task_num[data_parallel_rank]}")
        if task_added and self.active_task_num[data_parallel_rank] == 0:
            self.active_tasks_start_time = time.time()
            log_begin_event(
                f"Generate with model version {self.curr_rollout_instance_model_version[data_parallel_rank]}",
                psrl_logger,
                event_type=EventType.GEN,
            )
        if task_done and self.active_task_num[data_parallel_rank] == 1:
            duration = time.time() - self.active_tasks_start_time
            log_end_event(
                f"Generate with model version {self.curr_rollout_instance_model_version[data_parallel_rank]}",
                psrl_logger,
                event_type=EventType.GEN,
                duration=duration,
            )
        if self.active_task_num[data_parallel_rank] % self.log_active_tasks_interval == 0:
            log_single_event(
                f"Active tasks: {self.active_task_num[data_parallel_rank]} "
                f"({self.active_task_num[data_parallel_rank] / self.avg_max_active_tasks_len * 100:.2f}%)",
                psrl_logger,
                event_type=EventType.OTHER,
            )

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

        generator = self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
            data_parallel_rank=data_parallel_rank,
        )
        if data_parallel_rank not in self.active_task_num:
            self.active_task_num[data_parallel_rank] = 0
        self.active_task_num[data_parallel_rank] += 1
        self.log_active_tasks(data_parallel_rank, task_added=True)

        #### Post processing after generation ####

        # Get final response
        final_res: RequestOutput | None = None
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

        self.active_task_num[data_parallel_rank] -= 1
        self.log_active_tasks(data_parallel_rank, task_done=True)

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

        if data_parallel_rank not in self.active_task_num:
            self.active_task_num[data_parallel_rank] = 0
        self.active_task_num[data_parallel_rank] += 1
        self.log_active_tasks(data_parallel_rank, task_added=True)

        # Run the pooling forward pass.
        generator = self.engine.encode(
            prompt=prompt,
            pooling_params=self.pooling_params,
            request_id=request_id,
            data_parallel_rank=data_parallel_rank,
        )
        final_res: PoolingRequestOutput | None = None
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

        self.active_task_num[data_parallel_rank] -= 1
        self.log_active_tasks(data_parallel_rank, task_done=True)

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
                has_ps_data_plane(self.psrl_config.ps_mode),
            ),
        )

        self._is_init_nixl_client.set()

    async def nixl_convert_params(self):
        await self._is_init_model.wait()
        quantization = (self.psrl_config.get("nixl") or {}).get("publish_quantization")
        await self.collective_rpc(
            method="nixl_convert_params",
            args=(self.model_config, quantization),
        )

    async def nixl_protocol(self, mode: str = "full"):
        await self._is_init_model.wait()
        await self._is_init_nixl_client.wait()
        quantization = (self.psrl_config.get("nixl") or {}).get("publish_quantization")
        await self.collective_rpc(
            method="nixl_protocol",
            args=(self.model_config, mode, quantization),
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
        kv_cache_manager = self._assert_kv_cache_manager()
        assert tokens, "tokens must be a non-empty list."
        assert targets, "targets must be a non-empty list."
        assert all(target in ("gpu", "backend") for target in targets), (
            f"Invalid targets: {targets!r}. Must be a subset of ['gpu', 'backend']."
        )
        return await kv_cache_manager.pin(tokens, targets)

    async def kv_unpin(self, tokens: list[int], targets: list[str]) -> bool:
        """Unpin the cached prefix blocks/chunks for `tokens`."""
        kv_cache_manager = self._assert_kv_cache_manager()
        assert tokens, "tokens must be a non-empty list."
        assert targets, "targets must be a non-empty list."
        assert all(target in ("gpu", "backend") for target in targets), (
            f"Invalid targets: {targets!r}. Must be a subset of ['gpu', 'backend']."
        )
        return await kv_cache_manager.unpin(tokens, targets)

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

    async def pull_model_for_sync(
        self,
        ps_version: int,
        epoch: int | None = None,
        participants: list[int] | None = None,
    ) -> int:
        data_parallel_ranks = range(self.get_instance_num())
        data_parallel_rank = 0  # take dp 0 as representative for the replica

        if self.curr_rollout_instance_model_version[data_parallel_rank] >= ps_version:
            curr_model_version = self.curr_rollout_instance_model_version[data_parallel_rank]
            self.kv_set_current_version(curr_model_version)
            return curr_model_version

        self._pull_commit_deferred = True
        self._pull_commit_instance_ids = None
        reader_id = (self.base_worker_id, data_parallel_rank)
        lock = None
        try:
            max_retries = max(1, int(self.psrl_config.nixl.get("max_pull_attempts", 3)))
            for attempt in range(max_retries):
                lock = shared_pull_model_context_async(self.gen_interface.ps_manager_handle, reader=reader_id)
                async with lock:
                    self._pull_used_epoch = getattr(lock, "start_epoch", None)
                    self._pull_landed_version = None
                    self._pull_repaired = False
                    try:
                        with log_dual_events("Pull model (partial rollout)", psrl_logger, event_type=EventType.PULL):
                            await self.pull_model(epoch, participants)
                    except _PullDeferred as deferred:
                        psrl_logger.warning(
                            f"{self.base_worker_id}: pull deferred ({deferred}). "
                            "Waiting for the next published version."
                        )
                        if hasattr(lock, "commit_instance_ids"):
                            lock.commit_instance_ids = None
                        continue
                    if hasattr(lock, "commit_instance_ids"):
                        lock.commit_instance_ids = self._pull_commit_instance_ids
                        lock.pull_epoch = self._pull_used_epoch
                        lock.landed_version = self._pull_landed_version
                        lock.repaired = self._pull_repaired
                committed = getattr(lock, "committed_version", None)
                if committed is not None or getattr(lock, "commit_instance_ids", None) is None:
                    break
                psrl_logger.warning(
                    f"{self.base_worker_id}: pull commit rejected (attempt {attempt + 1}). "
                    "Re-pulling the next published version."
                )
                if attempt + 1 >= max_retries:
                    raise RuntimeError(
                        f"{self.base_worker_id}: pull commit rejected after a write. The instance "
                        "holds bytes from more than one version and must not generate."
                    )
                await self._wait_for_open_version(after=ps_version)
        finally:
            self._pull_commit_deferred = False

        committed = getattr(lock, "committed_version", None) if lock is not None else None
        curr_model_version = (
            committed
            if committed is not None
            else await self.gen_interface.ps_manager_handle.get_rollout_instance_model_version.remote(
                (self.base_worker_id, data_parallel_rank)
            )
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

    async def sync_with_ps(
        self,
        ps_version: int,
        pause_generation: bool = False,
        epoch: int | None = None,
        participants: list[int] | None = None,
    ):
        if pause_generation:
            await self.pause_for_sync()
        version = await self.pull_model_for_sync(ps_version, epoch, participants)
        if pause_generation:
            await self.resume_after_sync()
        return version

    async def pull_model(self, epoch: int | None = None, participants: list[int] | None = None):
        if self.psrl_config.ps_mode == "cpu" or self.psrl_config.ps_mode == "cpu_ref":
            await self.ray_pull_model()
        elif uses_nixl(self.psrl_config.ps_mode):
            await self.nixl_pull_model(epoch, participants)
        else:
            raise NotImplementedError(f"PSRL does not support PS mode '{self.psrl_config.ps_mode}' yet.")
        # Post-load transforms are non-idempotent, so only process freshly written weights.
        if not self.psrl_config.profile.fix_weight:
            await self.collective_rpc(method="finalize_weight_loading")
        if uses_nixl(self.psrl_config.ps_mode):
            pulled_instance_ids = [
                (self.base_worker_id, data_parallel_rank) for data_parallel_rank in range(self.get_instance_num())
            ]
            if getattr(self, "_pull_commit_deferred", False):
                self._pull_commit_instance_ids = pulled_instance_ids
            else:
                await self.gen_interface.ps_manager_handle.pull_model_state_dict_nixl.remote(pulled_instance_ids)
        # Important: the prefix cache needs to be cleared after pulling the model
        await self.clear_kv_cache()
        if self.kv_cache_manager is not None and self.kv_cache_manager.should_clear_on_weight_update:
            await self.kv_cache_manager.clear()
            psrl_logger.debug("Cleared LMCache backend after model weight update.")
        if self.kv_cache_manager is not None and self.kv_cache_manager.enabled:
            await self.kv_cache_manager.release_pin_groups()

    async def nixl_pull_model(self, epoch: int | None = None, participants: list[int] | None = None) -> None:
        assert self.gen_interface.ps_manager_handle is not None, "nixl_pull_model requires a PS manager handle"
        assert uses_nixl(self.psrl_config.ps_mode), (
            f"nixl_pull_model needs a NIXL transport, got ps_mode={self.psrl_config.ps_mode!r}."
        )
        if has_ps_data_plane(self.psrl_config.ps_mode):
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
        elif not self.psrl_config.profile.fix_weight:
            if epoch is None:
                self._solo_pulls = getattr(self, "_solo_pulls", 0) + 1
                epoch, participants = -self._solo_pulls, [self.get_replica_idx()]
            await self._pull_until_consistent(epoch, participants)
        psrl_logger.info("NIXL pull model done.")

    async def _pull_until_consistent(self, epoch: int, participants: list[int] | None) -> None:
        """Pull until the weights hold one live version, or defer and raise."""
        from psrl.utils.nixl.pull_engine import WeightRefreshFailed

        max_attempts = max(1, int(self.psrl_config.nixl.get("max_pull_attempts", 3)))
        ps_manager_handle = self.gen_interface.ps_manager_handle
        attempt_epoch, attempt_participants = epoch, participants
        last_versions: frozenset[int] = frozenset()
        last_reason: str | None = None
        for attempt in range(1, max_attempts + 1):
            (
                target_version,
                version_holders,
                writer_epoch,
                write_state,
            ) = await ps_manager_handle.get_nixl_version_state.remote()
            if write_state != "open":
                raise _PullDeferred(f"version closed for a write (state={write_state})")
            engine_epoch = writer_epoch if self.psrl_config.nixl.get("await_write_gate") is True else None
            verdicts = await self.engine.collective_rpc(
                "nixl_direct_pull_model_core",
                args=(attempt_epoch, attempt_participants, version_holders, target_version, engine_epoch),
            )
            self._pull_used_epoch = writer_epoch
            self._pull_repaired = any(item["repaired"] for item in verdicts)
            if any(not item["landed"] and item["reason"] == "preempted" for item in verdicts):
                raise _PullDeferred("pull preempted by a parameter write and not repairable")
            landed = [item for item in verdicts if item["landed"]]
            if len(landed) == len(verdicts):
                landed_versions = frozenset().union(*(item["versions"] for item in landed))
                if len(landed_versions) <= 1:
                    self._pull_landed_version = next(iter(landed_versions)) if landed_versions else None
                    return
                last_reason = "torn"
                last_versions = landed_versions
            else:
                torn = [item for item in verdicts if not item["landed"] and item["reason"] == "torn"]
                if not torn:
                    raise _PullDeferred(
                        f"{self.base_worker_id}: {sum(not item['landed'] for item in verdicts)} of "
                        f"{len(verdicts)} rank(s) found no live source for some keys."
                    )
                last_reason = "torn"
                last_versions = frozenset().union(*(item["versions"] for item in torn))

            if attempt < max_attempts:
                psrl_logger.warning(
                    f"{self.base_worker_id}: pull attempt {attempt}/{max_attempts} did not land "
                    f"({last_reason}, versions={sorted(last_versions)}, announced v{target_version}). "
                    "Re-pulling without peers."
                )
                self._solo_pulls = getattr(self, "_solo_pulls", 0) + 1
                attempt_epoch, attempt_participants = -self._solo_pulls, [self.get_replica_idx()]

        raise WeightRefreshFailed(
            f"{self.base_worker_id}: {max_attempts} pull attempt(s) did not land a single live "
            f"version (last {last_reason}, versions={sorted(last_versions)}). The weights mix "
            "versions and must not generate. The next sync will re-pull."
        )

    async def _wait_for_open_version(self, after: int) -> int:
        """Wait until the trainer version is open and at least `after`."""
        ps_manager_handle = self.gen_interface.ps_manager_handle
        timeout = float(self.psrl_config.nixl.get("preempt_repull_timeout_s", 600))
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            version, _, _, state = await ps_manager_handle.get_nixl_version_state.remote()
            if state == "open" and version >= after:
                return version
            await asyncio.sleep(0.05)
        raise RuntimeError(f"{self.base_worker_id}: the trainer did not publish a new open version within {timeout}s.")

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

        self._validate_launch_requirements()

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
                max_concurrency=self.max_concurrency,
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
                    master_address=master_address, master_port=master_port, dp_rpc_port=dp_rpc_port
                )
                for server in self.servers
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

        # AGENT(VERL): Only keep one server handle for PSRL
        server_handle = self.servers[0]
        self.servers = [server_handle]
        await self.servers[0].is_init_model.remote()
