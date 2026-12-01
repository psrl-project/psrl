import json
import logging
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
            argv += [
                "--coordinator-url",
                f"http://{self.coordinator_host}:{self.coordinator_port}",
            ]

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
        lmcache_raw: The resolved `psrl.lmcache` config node.
        tag: Server role, for example `rollout` or `validate`.
        is_reward_model: Whether this server serves a reward model.
        is_teacher_model: Whether this server serves a teacher model.
        is_single_turn: Whether this pool runs the generate-only agent loop.

    Returns:
        bool: True when the server should build and start LMCache.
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
