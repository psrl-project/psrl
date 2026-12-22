from enum import Enum
from importlib import import_module

from omegaconf import DictConfig

from psrl.sandbox.types import SandboxCapacityError, SandboxCommandTimeout, SandboxSessionLost

AGENT_LOOP_REGISTRY: dict[str, dict] = {}

# Lookup imports the module so `@register` runs without pulling optional loops at worker start.
_BUILTIN_AGENT_LOOP_MODULES = {
    "generate_only_agent": "psrl.workers.agent_loop.loops.generate_agent_loop",
    "multi_turn_agent": "psrl.workers.agent_loop.loops.multi_turn_agent_loop",
    "multi_turn_completion_agent": "psrl.workers.agent_loop.loops.multi_turn_completion_agent_loop",
    "mini_swe_agent": "psrl.workers.agent_loop.loops.mini_swe_agent_loop_v1",
    "mini_swe_harness": "psrl.workers.agent_loop.loops.mini_swe_harness_agent_loop",
    "mlgym_agent": "psrl.workers.agent_loop.loops.mlgym_agent_loop",
}


def register(agent_name: str):
    """Register an agent loop class with the given name.

    Args:
        agent_name (str): Name to register the agent loop under.

    Returns:
        function: Decorator function for registering the agent loop class.
    """
    from psrl.workers.agent_loop.loops.base_agent_loop import AgentLoopBase

    def decorator(subclass: type[AgentLoopBase]) -> type[AgentLoopBase]:
        fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
        AGENT_LOOP_REGISTRY[agent_name] = {"_target_": fqdn}
        return subclass

    return decorator


def get_agent_loop_config(agent_name: str) -> dict:
    """
    Return the Hydra config for a named agent loop.

    Built-in loops are imported on first lookup so `@register` can populate
    `AGENT_LOOP_REGISTRY` without loading optional implementations at import time.

    Args:
        agent_name (str): Registered agent loop name.

    Returns:
        dict: Registered class defaults containing `_target_`.

    Raises:
        ValueError: If the name is not a built-in loop and has not been registered.
    """
    if agent_name not in AGENT_LOOP_REGISTRY:
        module_name = _BUILTIN_AGENT_LOOP_MODULES.get(agent_name)
        if module_name is not None:
            import_module(module_name)
    if agent_name not in AGENT_LOOP_REGISTRY:
        raise ValueError(
            f"Unregistered agent loop: name={agent_name!r}, available={list(AGENT_LOOP_REGISTRY.keys())!r}."
        )
    return AGENT_LOOP_REGISTRY[agent_name]


class DictConfigWrap:
    """Wrapper for DictConfig to avoid hydra.utils.instantiate recursive resolve."""

    def __init__(self, config: DictConfig):
        self.config = config


class TerminateReason(Enum):
    """Why an agent-loop trajectory stopped."""

    FINISHED = "finished"
    MAX_RESPONSE_LENGTH_EXCEEDED = "max_response_length_exceeded"
    MAX_TURNS_EXCEEDED = "max_turns_exceeded"
    # Wall-clock exhaustion is distinct from the configured turn cap in metrics.
    AGENT_TIMEOUT = "agent_timeout"
    # The agent finished normally but grading failed or timed out, so the trajectory is
    # complete and trainable while carrying no verifier reward.
    VERIFIER_ERROR = "verifier_error"
    # An environment step exceeded `agent.env.step_timeout`. Both call sites build a
    # trajectory from the turns completed before the timeout, so this keeps its data.
    ENV_TIMEOUT = "env_timeout"
    TRAJECTORY_TIMEOUT = "trajectory_timeout"
    # A call inside the episode timed out (infrastructure fault rather than episode budget).
    DOWNSTREAM_TIMEOUT = "downstream_timeout"
    # Node capacity admission never granted the episode's sandbox.
    SANDBOX_CAPACITY_TIMEOUT = "sandbox_capacity_timeout"
    # The episode ran and produced data, but the grader sandbox was never admitted.
    GRADER_CAPACITY_TIMEOUT = "grader_capacity_timeout"
    # The sandbox stopped mid-episode (host/container lifecycle fault).
    CONTAINER_LOST = "container_lost"
    # Artifact collection failed inside the sandbox execution environment.
    SANDBOX_COLLECT_FAILED = "sandbox_collect_failed"
    # Cancelled from outside (typically shutdown).
    ROLLOUT_CANCELLED = "rollout_cancelled"
    ABORTED = "aborted"
    UNKNOWN = "unknown"
    ROLLOUT_ERROR = "rollout_error"

    @property
    def is_successful(self) -> bool:
        """Return whether the trajectory has usable training content."""
        return self in (
            TerminateReason.FINISHED,
            TerminateReason.MAX_TURNS_EXCEEDED,
            TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED,
            TerminateReason.AGENT_TIMEOUT,
            TerminateReason.VERIFIER_ERROR,
            TerminateReason.GRADER_CAPACITY_TIMEOUT,
            TerminateReason.ENV_TIMEOUT,
        )

    @property
    def is_ungraded(self) -> bool:
        """Return whether the episode ran but never received a verifier score."""
        return self in (TerminateReason.VERIFIER_ERROR, TerminateReason.GRADER_CAPACITY_TIMEOUT)

    @property
    def is_budget_truncated(self) -> bool:
        """Return whether a harness budget cut the episode off mid-work."""
        return self in (
            TerminateReason.MAX_TURNS_EXCEEDED,
            TerminateReason.MAX_RESPONSE_LENGTH_EXCEEDED,
        )

    @property
    def is_timeout(self) -> bool:
        """Return whether the configured episode budget stopped the trajectory."""
        return self is TerminateReason.TRAJECTORY_TIMEOUT

    @property
    def is_error(self) -> bool:
        """Return whether the slot was wasted by a transient error."""
        return self in (
            TerminateReason.ROLLOUT_ERROR,
            TerminateReason.DOWNSTREAM_TIMEOUT,
            TerminateReason.SANDBOX_CAPACITY_TIMEOUT,
            TerminateReason.CONTAINER_LOST,
            TerminateReason.SANDBOX_COLLECT_FAILED,
            TerminateReason.ROLLOUT_CANCELLED,
            TerminateReason.UNKNOWN,
        )

    @property
    def is_coordination_fault(self) -> bool:
        """Return whether scheduling or teardown ended the episode rather than the rollout."""
        return self in (
            TerminateReason.SANDBOX_CAPACITY_TIMEOUT,
            TerminateReason.GRADER_CAPACITY_TIMEOUT,
            TerminateReason.CONTAINER_LOST,
            TerminateReason.SANDBOX_COLLECT_FAILED,
            TerminateReason.ROLLOUT_CANCELLED,
        )

    @property
    def is_aborted(self) -> bool:
        """Return whether PSRL intentionally aborted the trajectory."""
        return self is TerminateReason.ABORTED

    def needs_worker_retry(self) -> bool:
        """Return whether the worker should re-run the episode in place."""
        if self.is_coordination_fault:
            return False
        return self.is_timeout or self.is_error

    def needs_manager_retry(self) -> bool:
        """Return whether manager must refill a wasted buffer slot."""
        return not self.is_successful and not self.is_aborted

    def counts_toward_refill_breaker(self) -> bool:
        """Return whether this failure is evidence that the run cannot make progress."""
        return self.needs_manager_retry() and not self.is_coordination_fault


_CANCELLATION_ERROR_NAMES = frozenset({"CancelledError", "TaskCancelledError"})


def classify_rollout_exception(exc: BaseException) -> TerminateReason | None:
    """Walk an exception chain (including RayTaskError.cause) and map known sandbox/cancel faults."""
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, SandboxCapacityError):
            return TerminateReason.SANDBOX_CAPACITY_TIMEOUT
        if isinstance(current, SandboxSessionLost):
            return TerminateReason.CONTAINER_LOST
        if isinstance(current, SandboxCommandTimeout):
            return TerminateReason.DOWNSTREAM_TIMEOUT
        if type(current).__name__ in _CANCELLATION_ERROR_NAMES:
            return TerminateReason.ROLLOUT_CANCELLED
        for link in (current.__cause__, current.__context__, getattr(current, "cause", None)):
            if isinstance(link, BaseException):
                pending.append(link)
    return None
