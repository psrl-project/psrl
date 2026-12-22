import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

_logger = logging.getLogger(__file__)

# Use the LMCache package connector rather than the copy bundled with vLLM,
# so both sides agree on the MP wire protocol.
MP_CONNECTOR_NAME = "LMCacheMPConnector"
MP_CONNECTOR_MODULE = "lmcache.integration.vllm.lmcache_mp_connector"

# Transfer engines the MP server's P2P subsystem registers.
SUPPORTED_TRANSFER_ENGINES = ("nixl", "mooncake_te")

# L1 eviction policies the MP server accepts.
SUPPORTED_EVICTION_POLICIES = ("LRU", "IsolatedLRU", "noop")

# Prefix-retention policies the MP server accepts.
SUPPORTED_PIN_POLICIES = ("off", "all", "tagged")

# Worker-to-server KV transfer paths the MP connector accepts.
SUPPORTED_MP_TRANSFER_MODES = ("auto", "engine_driven", "lmcache_driven")

# Alignment the MP server accepts. RDMA reads want a larger power of two.
MIN_L1_ALIGN_BYTES = 4096
RECOMMENDED_P2P_ALIGN_BYTES = 65536


@dataclass
class LMCacheConfig:
    """
    Configure LMCache KV cache offloading for PSRL.

    LMCache runs as a standalone multiprocess (MP) server per node, and vLLM
    workers are its clients. `offload_size_gb` is that server's L1 capacity,
    so it covers every vLLM rank connected to it and is not divided.
    """

    # --- Core ---

    # Whether to enable LMCache KV cache offloading.
    enable: bool = False

    # --- L1 cache (MP server) ---

    # L1 capacity in GiB for one MP server. Shared by all local KV ranks.
    offload_size_gb: float = 100.0

    # Token chunk size for hash-based KV indexing.
    # Must match the connector's block-derived chunking on every rank.
    chunk_size: int = 256

    # Hash algorithm for chunk keys ("blake3" or "sha256").
    hash_algorithm: str = "blake3"

    # L1 allocation alignment in bytes. Larger alignment is required for
    # efficient RDMA reads when P2P is enabled.
    l1_align_bytes: int = 4096

    # L1 eviction policy: "LRU", "IsolatedLRU", or "noop".
    eviction_policy: str = "LRU"

    # Grow the L1 allocation on demand instead of committing all of
    # `offload_size_gb` up front.
    l1_use_lazy: bool = True

    # L1 bytes committed at startup when `l1_use_lazy` is set. The server grows
    # the allocation from here up to `offload_size_gb` as it fills.
    l1_init_size_gb: int = 20

    # --- L1 pin groups (prefix retention across turns) ---
    # Which prefixes to pin: "off", "all", or "tagged".
    pin_policy: str = "off"

    # Fraction of L1 the pin groups may hold. Pinned objects cannot be evicted,
    # so this bounds what pinning may take from ordinary caching.
    pin_budget_ratio: float = 0.25

    # Idle seconds after which a pin group is released.
    pin_ttl_seconds: float = 600.0

    # --- L2 (optional local/remote tiers) ---

    # L2 adapters as JSON-serializable dicts, one per adapter.
    l2_adapters: list = field(default_factory=list)

    # L2 store and prefetch policies (LMCache adapter registry names).
    l2_store_policy: str = "default"
    l2_prefetch_policy: str = "default"

    # --- MP server runtime (endpoints allocated at launch) ---

    # Host the MP server binds for the worker message queue.
    server_host: str = "127.0.0.1"

    # Host the management HTTP server binds. Empty reuses `server_host`.
    # Set to a routable address when other instances call this server.
    http_host: str = ""

    # Host other instances use to reach this server's management HTTP API.
    # Empty reuses `http_host` then `server_host`.
    http_advertise_host: str = ""

    # ZMQ message-queue port. Zero means "allocate at launch".
    server_port: int = 0

    # Management HTTP port (clear/pin/prefetch). Zero means "allocate".
    http_port: int = 0

    # Instance identifier registered with the coordinator and advertised to
    # SMG. Set by the server actor before the MP server starts.
    lmcache_instance_id: str = ""

    # Replica this server belongs to. Registered as coordinator metadata so a
    # caller that names a replica can reach every one of its nodes.
    replica_id: str = ""

    # Runtime node count for coordinator membership checks, independent of the connector's server URLs.
    replica_nnodes: int = field(default=1, kw_only=True)

    # --- P2P transfer ---

    # Enable peer-to-peer KV sharing between instances.
    enable_p2p: bool = False

    # Node IP advertised for the RDMA transfer channel.
    p2p_advertise_host: str = ""

    # Transfer-channel server port. Zero means "allocate at launch".
    p2p_transfer_port: int = 0

    # Transfer engine: "nixl" (default) or "mooncake_te".
    p2p_transfer_engine: str = "nixl"

    # P2P lookup and load timeouts in seconds.
    p2p_lookup_timeout_s: float = 30.0
    p2p_load_timeout_s: float = 30.0

    # --- Coordinator ---

    # Host where the MP coordinator runs (defaults to ps_manager_ip).
    coordinator_host: str = ""

    # Coordinator HTTP port.
    coordinator_port: int = 9300

    # Coordinator startup timeout in seconds for contended manager nodes.
    coordinator_health_timeout_s: int = 300

    # Report cache events to the coordinator. Required for fleet-level
    # views and for the LMCache-tier KV event stream.
    coordinator_event_reporting: bool = False

    # --- Connector ---

    # Timeout in seconds for MP message-queue requests.
    mq_timeout_s: int = 300

    # Every MP server backing one replica, ordered by node rank, as `host:port`
    # strings. Empty keeps the replica a single-server deployment for kv_rank.
    mp_server_urls: list = field(default_factory=list)

    # Interval in seconds between connector heartbeats to the MP server.
    heartbeat_interval_s: int = 10

    # How KV reaches the MP server. PSRL runs vLLM's sleep mode, whose KV
    # allocations are owned by a pluggable allocator and are not exportable deployment whose KV memory is exportable.
    mp_transfer_mode: str = "engine_driven"

    # Defer stores and submit finished requests in batches, so the GPU-to-L1
    # copy does not sit on the request path. `request_finished` still returns
    lazy_offload: bool = False

    # Number of finished requests that makes a lazy batch eligible.
    lazy_offload_threshold: int = 100

    # Maximum requests selected per lazy batch.
    lazy_offload_select_count: int = 10

    # Submit the LMCache lookup as soon as a request is scheduled.
    eager_prefetch: bool = False

    # Report per-step GPU block allocation deltas to the MP server. Only the
    # optional L0 observability view consumes them, and PSRL reads the KV event
    report_block_allocations: bool = False

    # --- Cache behaviour ---

    # Clear the LMCache backend after a model weight update (not with P2P).
    clear_on_weight_update: bool = False

    # Tag KV entries with the model version so weights never collide.
    # Required with P2P, where the tier cannot be cleared on weight sync.
    multi_version_kv: bool = True

    # Publish KV cache events so routing can score the off-GPU cache tier.
    enable_kv_events: bool = False

    # Let validation instances offload KV. Validation prompts are single-turn,
    # unique within a run, and version-fenced after a weight update, so stores
    enable_validation: bool = False

    # Let a single-turn rollout (generate-only agent) offload KV. Such a pool
    # has no within-trajectory reuse, and cross-step reuse is fenced by the
    enable_single_turn: bool = False

    # --- GPU pin budget (PSRL-side) ---

    # Maximum simultaneously pinned GPU KV blocks. Zero disables the limit.
    gpu_pin_block_budget: int = 0

    # --- Derived configuration ---

    @property
    def n_servers(self) -> int:
        """
        Number of MP servers the connector sees backing this replica.

        Must match what `LMCacheMPConnector` resolves, because it divides the
        replica's KV into that many rank shards and encodes the count into
        every cache key.

        Returns:
            int: Count of configured server URLs, or 1 for the single-server
            deployment that `server_host` and `server_port` describe.
        """
        return len(self.mp_server_urls) or 1

    @property
    def resolved_http_host(self) -> str:
        """Host the management HTTP server binds to."""
        return self.http_host or self.server_host

    @property
    def resolved_http_advertise_host(self) -> str:
        """Host other instances use to reach the management HTTP server."""
        return self.http_advertise_host or self.resolved_http_host

    @property
    def http_base_url(self) -> str:
        """Base URL of this node's management HTTP API."""
        return f"http://{self.resolved_http_advertise_host}:{self.http_port}"

    @property
    def event_stream_url(self) -> str:
        """Endpoint consumers subscribe to for the LMCache-tier event stream."""
        return f"{self.http_base_url}/cache/events/stream"

    @property
    def coordinator_url(self) -> str:
        """HTTP endpoint of the shared MP coordinator."""
        return f"http://{self.coordinator_host}:{self.coordinator_port}"

    def coordinator_metadata(self) -> dict[str, str]:
        """
        Build the free-form metadata this server registers with the coordinator.

        Consumers read it back from `GET /instances`, so it is how a peer or a
        router discovers which replica a server belongs to and where its event
        stream lives.

        Returns:
            dict[str, str]: Registration metadata, possibly empty.
        """
        metadata: dict[str, str] = {}
        if self.replica_id:
            metadata["replica_id"] = self.replica_id
            if self.enable_p2p:
                metadata["replica_nnodes"] = str(self.replica_nnodes)
        if self.replica_id and self.lmcache_instance_id:
            metadata["node_instance_id"] = self.lmcache_instance_id
        if self.coordinator_event_reporting and self.enable_kv_events:
            metadata["event_stream_url"] = self.event_stream_url
        return metadata

    def to_connector_extra_config(self) -> dict:
        """
        Build the vLLM connector extra config for the MP client.

        Returns:
            dict: Keys consumed by `LMCacheMPConnector` via
                `kv_transfer_config.kv_connector_extra_config`.
        """
        assert self.mp_transfer_mode in SUPPORTED_MP_TRANSFER_MODES, (
            f"mp_transfer_mode must be one of {SUPPORTED_MP_TRANSFER_MODES}, got {self.mp_transfer_mode!r}."
        )
        if self.lazy_offload:
            assert self.lazy_offload_threshold >= 1, (
                f"lazy_offload_threshold must be >= 1, got {self.lazy_offload_threshold}."
            )
            assert self.lazy_offload_select_count >= 1, (
                f"lazy_offload_select_count must be >= 1, got {self.lazy_offload_select_count}."
            )
        extra = {
            "lmcache.mp.host": self.server_host,
            "lmcache.mp.port": self.server_port,
            "lmcache.mp.mq_timeout": self.mq_timeout_s,
            "lmcache.mp.heartbeat_interval": self.heartbeat_interval_s,
            "lmcache.mp.eager_prefetch": self.eager_prefetch,
            "lmcache.mp.mp_transfer_mode": self.mp_transfer_mode,
            "lmcache.mp.report_block_allocations": self.report_block_allocations,
        }
        if self.lazy_offload:
            extra.update(
                {
                    "lmcache.mp.lazy_offload": True,
                    "lmcache.mp.lazy_offload_threshold": self.lazy_offload_threshold,
                    "lmcache.mp.lazy_offload_select_count": self.lazy_offload_select_count,
                }
            )
        if self.mp_server_urls:
            # The connector prefers `server_urls` over `host`/`port`, and
            # derives `n_servers` from its length.
            extra["lmcache.mp.server_urls"] = ",".join(self.mp_server_urls)
        return extra

    def to_engine_kwargs(self) -> dict:
        """
        Translate this config into vLLM engine kwargs.

        Returns:
            dict: Key-value pairs to merge into `llm_kwargs`.
        """
        if not self.enable:
            return {}

        assert self.server_port > 0, (
            "LMCache MP server port is unset. Allocate runtime ports before building engine kwargs."
        )
        assert all(self.mp_server_urls), f"mp_server_urls must not contain empty entries, got {self.mp_server_urls!r}."

        return {
            "kv_transfer_config": {
                "kv_connector": MP_CONNECTOR_NAME,
                "kv_connector_module_path": MP_CONNECTOR_MODULE,
                "kv_role": "kv_both",
                "kv_connector_extra_config": self.to_connector_extra_config(),
            },
        }

    def to_server_argv(self) -> list[str]:
        """
        Build the `lmcache server` argv for one node's MP server.

        Runtime endpoints (`server_port`, `http_port`) must be allocated
        before calling this.

        Returns:
            list[str]: Arguments excluding the `lmcache server` prefix.
        """
        assert self.server_port > 0, "MP server port must be allocated before launch."
        assert self.http_port > 0, "MP server HTTP port must be allocated before launch."
        assert self.eviction_policy in SUPPORTED_EVICTION_POLICIES, (
            f"eviction_policy must be one of {SUPPORTED_EVICTION_POLICIES}, got {self.eviction_policy!r}."
        )
        assert self.l1_align_bytes >= MIN_L1_ALIGN_BYTES, (
            f"l1_align_bytes must be at least {MIN_L1_ALIGN_BYTES}, got {self.l1_align_bytes}."
        )
        assert self.l1_init_size_gb >= 1, f"l1_init_size_gb must be at least 1, got {self.l1_init_size_gb}."
        assert self.l1_init_size_gb <= self.offload_size_gb, (
            f"l1_init_size_gb ({self.l1_init_size_gb}) must not exceed offload_size_gb ({self.offload_size_gb})."
        )
        assert self.pin_policy in SUPPORTED_PIN_POLICIES, (
            f"pin_policy must be one of {SUPPORTED_PIN_POLICIES}, got {self.pin_policy!r}."
        )
        assert self.mp_transfer_mode in SUPPORTED_MP_TRANSFER_MODES, (
            f"mp_transfer_mode must be one of {SUPPORTED_MP_TRANSFER_MODES}, got {self.mp_transfer_mode!r}."
        )
        assert 0.0 <= self.pin_budget_ratio <= 1.0, (
            f"pin_budget_ratio must be within [0.0, 1.0], got {self.pin_budget_ratio}."
        )
        assert self.pin_ttl_seconds > 0, f"pin_ttl_seconds must be > 0, got {self.pin_ttl_seconds}."
        if self.pin_policy != "off":
            # Pinned objects cannot be reclaimed without eviction, so the pair
            # would let the first prefix that fills L1 wedge every later store.
            assert self.eviction_policy != "noop", (
                f"pin_policy={self.pin_policy!r} needs an eviction policy that can "
                "reclaim pinned objects, but eviction_policy is 'noop'."
            )
        if self.enable_p2p:
            assert self.p2p_transfer_engine in SUPPORTED_TRANSFER_ENGINES, (
                f"p2p_transfer_engine must be one of {SUPPORTED_TRANSFER_ENGINES}, got {self.p2p_transfer_engine!r}."
            )
            if self.l1_align_bytes < RECOMMENDED_P2P_ALIGN_BYTES:
                _logger.warning(
                    "[LMCache] l1_align_bytes=%d is below the %d recommended for "
                    "P2P RDMA reads. Transfers still work but are less efficient.",
                    self.l1_align_bytes,
                    RECOMMENDED_P2P_ALIGN_BYTES,
                )

        argv = [
            "--l1-size-gb",
            str(self.offload_size_gb),
            "--host",
            self.server_host,
            "--port",
            str(self.server_port),
            "--http-host",
            self.resolved_http_host,
            "--http-port",
            str(self.http_port),
            "--chunk-size",
            str(self.chunk_size),
            "--hash-algorithm",
            self.hash_algorithm,
            "--l1-align-bytes",
            str(self.l1_align_bytes),
            "--eviction-policy",
            self.eviction_policy,
            "--l1-init-size-gb",
            str(self.l1_init_size_gb),
            "--l1-use-lazy" if self.l1_use_lazy else "--no-l1-use-lazy",
            "--l1-pin-policy",
            self.pin_policy,
            "--l1-pin-budget-ratio",
            str(self.pin_budget_ratio),
            "--l1-pin-ttl-seconds",
            str(self.pin_ttl_seconds),
            # The server registers handlers for exactly this path. It defaults
            # to the handle-based one, so the copy path is unreachable unless declared here.
            "--supported-transfer-mode",
            self.mp_transfer_mode,
        ]

        if self.lmcache_instance_id:
            argv += ["--instance-id", self.lmcache_instance_id]

        if self.l2_adapters:
            for adapter in self.l2_adapters:
                argv += ["--l2-adapter", _to_json(adapter)]
            argv += ["--l2-store-policy", self.l2_store_policy]
            argv += ["--l2-prefetch-policy", self.l2_prefetch_policy]

        if self.enable_p2p:
            assert self.p2p_advertise_host, "p2p_advertise_host is required when enable_p2p is set."
            assert self.p2p_transfer_port > 0, "p2p_transfer_port must be allocated when enable_p2p is set."
            assert self.coordinator_host, "coordinator_host is required when enable_p2p is set."
            transfer_url = f"{self.p2p_advertise_host}:{self.p2p_transfer_port}"
            argv += [
                "--p2p-advertise-url",
                transfer_url,
                "--p2p-listen-url",
                transfer_url,
                "--p2p-transfer-engine",
                self.p2p_transfer_engine,
                "--p2p-lookup-timeout",
                str(self.p2p_lookup_timeout_s),
                "--p2p-load-timeout",
                str(self.p2p_load_timeout_s),
            ]

        if self.coordinator_host:
            argv += ["--coordinator-url", self.coordinator_url]
            if self.http_advertise_host:
                # Match the address used by Ray even when the default network route uses another interface.
                argv += ["--coordinator-advertise-ip", self.http_advertise_host]

        if self.coordinator_event_reporting:
            argv += ["--coordinator-event-reporting"]
            if self.enable_kv_events:
                argv += ["--coordinator-event-stream-enable"]

        # Registration metadata tells peers and routers which replica this
        # server belongs to and where its event stream lives.
        metadata = self.coordinator_metadata() if self.coordinator_host else {}
        if metadata:
            argv += ["--coordinator-metadata", _to_json(metadata)]

        return argv

    def to_coordinator_argv(self) -> list[str]:
        """
        Build the `lmcache coordinator` argv for the cluster-wide coordinator.

        Returns:
            list[str]: Arguments excluding the `lmcache coordinator` prefix.
        """
        assert self.coordinator_host, "coordinator_host must be set before launch."
        return [
            "--host",
            "0.0.0.0",
            "--port",
            str(self.coordinator_port),
        ]


def _to_json(value) -> str:
    """
    Serialize an L2 adapter spec to the JSON string the CLI expects.

    Args:
        value: Adapter spec as a mapping or an already-serialized string.

    Returns:
        str: JSON text.
    """
    return value if isinstance(value, str) else json.dumps(value)


def enable_for_pool(
    lmcache_raw: Mapping[str, Any],
    tag: str,
    *,
    is_reward_model: bool = False,
    is_teacher_model: bool = False,
    is_single_turn: bool = False,
) -> bool:
    """
    Whether a rollout pool should offload KV for this server.

    Validation is single-turn, unique within a run, and fenced by the model
    version after every weight update, so its stores can never be read back.
    Reward and teacher models produce no reusable generation KV at all. A
    generate-only rollout pool has the same problem: one request per trajectory
    and a new version every step. All of them would pay the copy for nothing.
    Partial-rollout P2P is the exception: a request re-routed mid-generation
    still avoids a re-prefill when the prefix migrates with it.

    Args:
        lmcache_raw: The resolved CPU backend config node.
        tag: Server role, for example `rollout` or `validate`.
        is_reward_model: Whether this server serves a reward model.
        is_teacher_model: Whether this server serves a teacher model.
        is_single_turn: Whether this pool runs the generate-only agent loop.

    Returns:
        bool: True when this pool can reuse external KV.
    """
    if not lmcache_raw.get("enable", False):
        return False
    if is_reward_model or is_teacher_model:
        return False
    if tag == "validate" and not lmcache_raw.get("enable_validation", False):
        return False
    if (
        is_single_turn
        and not lmcache_raw.get("enable_single_turn", False)
        # P2P is the exception: a partial rollout re-routed mid-generation
        # still avoids a re-prefill by migrating the prefix to the new instance.
        and not lmcache_raw.get("enable_p2p", False)
    ):
        return False
    return True


def parse_size(value: int | str) -> int:
    """
    Resolve a per-rank size in bytes using vLLM's binary unit multipliers.
    """
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(gb|mb|kb|b)?", value.strip().lower())
        if match:
            size = float(match[1]) * {"gb": 1024**3, "mb": 1024**2, "kb": 1024, "b": 1}[match[2] or "b"]
            if math.isfinite(size) and size >= 1:
                return int(size)
    raise ValueError(f"Expected positive bytes or a size in B, KB, MB or GB, got {value!r}.")


@dataclass(frozen=True)
class MooncakeConfig:
    """
    Configure a private embedded store and its native vLLM connector.
    """

    enable: bool = False
    mode: str = "embedded"
    protocol: str = "tcp"
    device_name: str = ""
    enable_offload: bool = False
    master_server_address: str = "127.0.0.1:0"
    startup_timeout_s: float = 60
    drain_timeout_s: float = 120
    runtime_dir: str = ""
    cache_prefix: str = "psrl"
    global_segment_size: int | str = "8GB"
    local_buffer_size: int | str = "1GB"
    load_async: bool = True
    lookup_async: bool = False
    save_decode_cache: bool = False

    def __post_init__(self) -> None:
        if self.mode != "embedded" or self.protocol != "tcp" or self.enable_offload is not False:
            raise ValueError("Mooncake requires mode=embedded, protocol=tcp and enable_offload=false.")
        if self.load_async is not True:
            raise ValueError("MooncakeStoreConnector in vLLM 0.30.0 requires load_async=true.")
        if not all(isinstance(flag, bool) for flag in (self.enable, self.lookup_async, self.save_decode_cache)):
            raise ValueError("Mooncake enable, lookup_async and save_decode_cache must be booleans.")
        if not isinstance(self.runtime_dir, str) or not isinstance(self.device_name, str):
            raise ValueError("Mooncake runtime_dir and device_name must be strings.")
        if not isinstance(self.cache_prefix, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]+", self.cache_prefix):
            raise ValueError("Use letters, digits, dots, hyphens or underscores for mooncake.cache_prefix.")
        address = self.master_server_address
        if not isinstance(address, str) or not re.fullmatch(r"127\.0\.0\.1:\d{1,5}", address) or self.port > 65535:
            raise ValueError("Mooncake requires a dedicated local Master at 127.0.0.1:port. Use port 0 to allocate.")
        for seconds in (self.startup_timeout_s, self.drain_timeout_s):
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Mooncake timeouts must be positive finite numbers, got {seconds!r}.")
        self.memory_budget(1)

    @property
    def port(self) -> int:
        return int(self.master_server_address.rsplit(":", 1)[1])

    def memory_budget(self, ranks: int) -> tuple[int, int]:
        """
        Return total shared segment bytes and total private buffer bytes.
        """
        if type(ranks) is not int or ranks < 1:
            raise ValueError(f"Expected a positive number of contributing ranks, got {ranks!r}.")
        return parse_size(self.global_segment_size) * ranks, parse_size(self.local_buffer_size) * ranks

    def store_config(self) -> dict:
        """
        Build the worker JSON after the owned Master has a concrete endpoint.
        """
        if not self.port:
            raise ValueError("Allocate the Mooncake Master port before writing the worker config.")
        return {
            "mode": self.mode,
            "metadata_server": "P2PHANDSHAKE",
            "master_server_address": self.master_server_address,
            "global_segment_size": parse_size(self.global_segment_size),
            "local_buffer_size": parse_size(self.local_buffer_size),
            "protocol": self.protocol,
            "device_name": self.device_name,
            "enable_offload": self.enable_offload,
        }

    def to_engine_kwargs(self) -> dict:
        if not self.enable:
            return {}
        return {
            "kv_transfer_config": {
                "kv_connector": "MooncakeStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "recompute",
                "kv_connector_extra_config": {
                    "cache_prefix": self.cache_prefix,
                    # vLLM derives the lookup and reset IPC socket name from this port.
                    "lookup_rpc_port": self.port,
                    "load_async": self.load_async,
                    "lookup_async": self.lookup_async,
                    "save_decode_cache": self.save_decode_cache,
                },
            },
        }


def resolve_backend(
    psrl_config: Mapping[str, Any],
    rollout_config: Mapping[str, Any],
    tag: str = "rollout",
    *,
    is_reward_model: bool = False,
) -> str:
    """
    Validate switches before startup and resolve the connector for one pool.
    """
    lm = psrl_config.get("lmcache") or {}
    mc = psrl_config.get("mooncake") or {}
    lm_enabled = lm.get("enable", False)
    mc_enabled = mc.get("enable", False)
    if type(lm_enabled) not in (bool, int) or lm_enabled not in (0, 1):
        raise ValueError("Use a boolean or 0/1 for psrl.lmcache.enable.")
    if not isinstance(mc_enabled, bool):
        raise ValueError("Use a boolean for psrl.mooncake.enable.")
    if lm_enabled and mc_enabled:
        raise ValueError("Enable only one of psrl.lmcache.enable and psrl.mooncake.enable.")
    if not lm_enabled and not mc_enabled:
        return "none"

    mooncake = MooncakeConfig(**mc) if mc_enabled else None
    if mooncake is not None:
        routing = (psrl_config.get("rollout_coordination") or {}).get("routing_strategy") or {}
        if (
            any(
                lm.get(key) for key in ("enable_p2p", "enable_kv_events", "coordinator_event_reporting", "l2_adapters")
            )
            or lm.get("pin_policy", "off") != "off"
            or (routing.get("kv_transfer") or {}).get("enable")
            or (routing.get("cache_aware_policy") or {}).get("lmcache_overlap_weight", 0)
        ):
            raise ValueError("Disable LMCache P2P, KV transfer, events, overlap scoring, pin groups and L2 adapters.")
        if tag != "rollout":
            return "none"

    agent = rollout_config.get("agent") or {}
    if not enable_for_pool(
        mc if mc_enabled else lm,
        tag,
        is_reward_model=is_reward_model or tag == "reward",
        is_teacher_model=tag == "teacher",
        is_single_turn=agent.get("default_agent_loop") == "generate_only_agent",
    ):
        return "none"
    raw = (rollout_config.get("engine_kwargs") or {}).get("vllm") or {}
    engine = {}
    for key, value in raw.items():
        if value is None:
            continue
        key = key.replace("-", "_")
        if mooncake is None:
            # vLLM activates native offloading only when a size is supplied.
            if key == "kv_offloading_backend" and value == "native":
                continue
            if key == "kv_transfer_config" and isinstance(value, Mapping) and not value:
                continue
        if key.partition(".")[0] in {"config", "kv_transfer_config", "kv_offloading_size", "kv_offloading_backend"}:
            raise ValueError(f"Remove conflicting vLLM option {key!r} and use PSRL cache switches.")
        engine[key] = value
    if (
        not rollout_config.get("enable_prefix_caching", True)
        or engine.get("enable_prefix_caching", True) is not True
        or engine.get("no_enable_prefix_caching")
    ):
        raise ValueError("Enable prefix caching for the external KV cache backend.")
    if rollout_config.get("enable_rollout_routing_replay") or engine.get("enable_return_routed_experts"):
        raise ValueError("Disable routed expert replay when using a KV connector in vLLM 0.30.0.")
    if mooncake is None:
        return "lmcache"

    if engine.get("cpu_offload_gb", 0) or engine.get("offload_group_size", 0):
        raise ValueError("Disable cpu_offload_gb and offload_group_size for the Mooncake KV cache experiment.")
    deployment = psrl_config.get("deployment") or {}
    replicas = deployment.get("n_rollout_instances", 1)
    if type(replicas) is not int or replicas < 1:
        raise ValueError("Mooncake requires a positive integer n_rollout_instances.")
    if replicas > 1 and mooncake.port:
        raise ValueError("Set psrl.mooncake.master_server_address=127.0.0.1:0 for independent rollout replicas.")
    dimensions = (
        deployment.get("rollout_nnodes_per_instance", 1),
        deployment.get("rollout_ngpus_per_node_per_instance", 1),
        rollout_config.get("tensor_model_parallel_size", 1),
        rollout_config.get("pipeline_model_parallel_size", 1),
        rollout_config.get("data_parallel_size", 1),
        rollout_config.get("expert_parallel_size", 1),
    )
    if (
        any(size != 1 for size in dimensions)
        or any(
            engine.get(key, 1) != 1
            for key in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
        or engine.get("distributed_executor_backend", "mp") != "mp"
        or deployment.get("trainer_pool_idle_rollout_instances", 0)
        or (deployment.get("heterogeneous_rollout") or {}).get("enable")
    ):
        raise ValueError("Mooncake requires one GPU per rollout replica with mp and TP=PP=DP=EP=1.")
    return "mooncake"
