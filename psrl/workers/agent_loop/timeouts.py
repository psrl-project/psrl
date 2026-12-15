"""Episode and post-episode grading wall-clock budgets for one rollout."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_TRAJECTORY_TIMEOUT_S = 7200.0
LIFETIME_SLACK_S = 3600.0


@dataclass(frozen=True)
class RolloutTimeouts:
    """Resolved episode and grading budgets."""

    trajectory_timeout_s: float
    grading_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.trajectory_timeout_s <= 0:
            raise ValueError(
                f"rollout.agent.trajectory_timeout must be greater than zero, got {self.trajectory_timeout_s!r}."
            )
        if self.grading_timeout_s is not None and self.grading_timeout_s <= 0:
            raise ValueError(
                f"rollout.agent.grading_timeout must be greater than zero or null, got {self.grading_timeout_s!r}."
            )

    def describe(self) -> str:
        """Return a one-line summary of the two budgets for startup logging."""
        grading = "unbounded" if self.grading_timeout_s is None else f"{self.grading_timeout_s:.0f}s"
        return f"trajectory={self.trajectory_timeout_s:.0f}s, grading={grading}"

    @property
    def sandbox_lifetime_s(self) -> float:
        """Return total sandbox lifetime covering episode, grading, and provisioning slack."""
        return self.trajectory_timeout_s + (self.grading_timeout_s or 0.0) + LIFETIME_SLACK_S


def resolve_from_config(config) -> RolloutTimeouts:
    """Read and validate the episode and grading budgets from trainer config."""
    agent_config = config.gen_actor_rollout_ref.rollout.agent
    raw_trajectory = agent_config.get("trajectory_timeout")
    raw_grading = agent_config.get("grading_timeout")
    return RolloutTimeouts(
        trajectory_timeout_s=DEFAULT_TRAJECTORY_TIMEOUT_S if raw_trajectory is None else float(raw_trajectory),
        grading_timeout_s=None if raw_grading is None else float(raw_grading),
    )
