"""Service-independent sandbox requirements and command results."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class SandboxStatus(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    EXITED = "exited"
    TERMINATED = "terminated"
    UNKNOWN = "unknown"


class SandboxExitReason(str, Enum):
    """Identify why the runtime stopped a sandbox."""

    RELEASED = "released"
    REAPED_IDLE = "reaped_idle"
    REAPED_LIFETIME = "reaped_lifetime"
    RECLAIMED_ORPHAN = "reclaimed_orphan"
    OOM = "oom"
    CONTAINER_EXITED = "exited"
    CONTAINER_RUNTIME_GONE = "runtime_gone"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Mount:
    """Expose a host path inside the sandbox."""

    source: str
    target: str
    read_only: bool

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("A mount requires both a source and a target path.")


@dataclass(frozen=True)
class SandboxSpec:
    """
    Describe one execution. Adapters must reject requirements they cannot honor.
    """

    image: str
    episode_id: str
    cpu_count: float
    memory_mb: int
    lifetime_s: int
    persistent_shell: bool
    mounts: tuple[Mount, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, str] = field(default_factory=dict)
    disk_mb: int | None = None
    workdir: str | None = None

    def __post_init__(self) -> None:
        if not self.image.strip() or not self.episode_id.strip():
            raise ValueError("Each sandbox needs an image and a unique episode ID.")
        limits = (self.cpu_count, self.memory_mb, self.lifetime_s)
        if any(not math.isfinite(value) or value <= 0 for value in limits):
            raise ValueError("Sandbox CPU count, memory and lifetime must be finite and positive.")
        if self.disk_mb is not None and self.disk_mb <= 0:
            raise ValueError("Sandbox disk space must be positive.")


@dataclass(frozen=True)
class ExecResult:
    """Return command output independently of the service transport."""

    exit_code: int
    stdout: str
    stderr: str = ""
    truncated: bool = False


class SandboxError(RuntimeError):
    """The sandbox service failed to complete an operation."""


class SandboxCapabilityError(SandboxError):
    """The service cannot satisfy the requested execution conditions."""


class SandboxCapacityError(SandboxError):
    """The service could not allocate the requested resources."""


class SandboxBusyError(SandboxCapacityError):
    """A capable node has no free capacity. No sandbox was created."""


class SandboxSetupError(SandboxError):
    """The sandbox could not prepare the task environment."""


class SandboxTransportError(SandboxError):
    """The connection failed before the service could confirm the outcome."""


class SandboxCommandTimeout(SandboxError, TimeoutError):
    """The service stopped the command and the sandbox remains usable."""


class SandboxSessionLost(SandboxError):
    """
    The episode can no longer use its sandbox.

    A missing `exit_code` means the runtime did not observe a code.
    """

    def __init__(
        self,
        message: str,
        *,
        sandbox_id: str = "",
        exit_reason: SandboxExitReason = SandboxExitReason.UNKNOWN,
        exit_code: int | None = None,
        finished_at: str = "",
        state_error: str = "",
    ) -> None:
        super().__init__(message)
        self.sandbox_id = sandbox_id
        self.exit_reason = exit_reason
        self.exit_code = exit_code
        self.finished_at = finished_at
        self.state_error = state_error


class SandboxOomError(SandboxSessionLost):
    """The runtime confirmed that the sandbox ran out of memory."""
