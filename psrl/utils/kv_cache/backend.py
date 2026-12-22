"""Lifecycle of a CPU cache connected to one rollout engine."""

from abc import ABC, abstractmethod


class KVCacheBackend(ABC):
    """Own the service and the connector policy for a single CPU cache."""

    name: str
    # A shared key space needs an explicit pause and a bounded drain before mutation.
    requires_barrier = False
    drain_timeout_s: float | None = None

    @abstractmethod
    async def start(self) -> None:
        """Start the service before vLLM resolves its engine arguments."""

    @abstractmethod
    def get_engine_kwargs(self) -> dict:
        """Build the connector arguments from the running service."""

    @abstractmethod
    def configure_engine(self, vllm_config) -> None:
        """Check the final engine layout and derive any per-rank metadata."""

    def require_healthy(self) -> None:
        """Raise if the service can no longer serve the attached engine."""
        return None

    async def watch(self) -> None:
        """Raise on unexpected loss of a monitored service."""
        return None

    async def drain(self, engine, *, require_empty: bool = False) -> None:
        """Wait for outstanding connector work after admission has stopped."""
        if self.requires_barrier or require_empty:
            raise NotImplementedError(f"{self.name} requires an explicit connector drain.")

    async def invalidate(self, engine, *, reset_connector: bool, weight_update: bool) -> None:
        """Reset prefix state according to the backend's weight version policy."""
        await engine.reset_prefix_cache(reset_connector=reset_connector)

    async def after_weight_update(self) -> None:
        """Release backend state after all local engine caches have been reset."""
        return None

    @abstractmethod
    async def close(self) -> None:
        """Release all actor-owned resources, including after a partial start."""
