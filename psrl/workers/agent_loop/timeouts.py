"""Episode wall-clock budget for one rollout."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_TRAJECTORY_TIMEOUT_S = 7200.0


@dataclass(frozen=True)
class RolloutTimeouts:
    """Resolved episode wall-clock budget."""

    trajectory_timeout_s: float | None = DEFAULT_TRAJECTORY_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.trajectory_timeout_s is not None and self.trajectory_timeout_s <= 0:
            raise ValueError(
                "rollout.agent.trajectory_timeout must be greater than zero or null, "
                f"got {self.trajectory_timeout_s!r}."
            )

    def describe(self) -> str:
        """Return a one-line summary of the episode budget for startup logging."""
        if self.trajectory_timeout_s is None:
            return "trajectory=unbounded"
        return f"trajectory={self.trajectory_timeout_s:.0f}s"


def resolve_from_config(config) -> RolloutTimeouts:
    """Read and validate the episode budget from trainer config."""
    agent_config = config.gen_actor_rollout_ref.rollout.agent
    raw_trajectory = agent_config.get("trajectory_timeout", DEFAULT_TRAJECTORY_TIMEOUT_S)
    return RolloutTimeouts(
        trajectory_timeout_s=None if raw_trajectory is None else float(raw_trajectory),
    )
