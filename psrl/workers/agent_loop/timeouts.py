"""Episode and post-episode grading wall-clock budgets for one rollout."""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_TRAJECTORY_TIMEOUT_S = 7200.0
LIFETIME_SLACK_S = 3600.0


@dataclass(frozen=True)
class RolloutTimeouts:
    """Resolved episode and post-episode grading wall-clock budgets."""

    trajectory_timeout_s: float | None = DEFAULT_TRAJECTORY_TIMEOUT_S
    grading_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.trajectory_timeout_s is not None and self.trajectory_timeout_s <= 0:
            raise ValueError(
                "rollout.agent.trajectory_timeout must be greater than zero or null, "
                f"got {self.trajectory_timeout_s!r}."
            )
        if self.grading_timeout_s is not None and self.grading_timeout_s <= 0:
            raise ValueError(
                f"rollout.agent.grading_timeout must be greater than zero or null, got {self.grading_timeout_s!r}."
            )

    def describe(self) -> str:
        """Return a one-line summary of the budgets for startup logging."""
        traj = "unbounded" if self.trajectory_timeout_s is None else f"{self.trajectory_timeout_s:.0f}s"
        grading = "unbounded" if self.grading_timeout_s is None else f"{self.grading_timeout_s:.0f}s"
        return f"trajectory={traj}, grading={grading}"

    @property
    def sandbox_lifetime_s(self) -> int:
        """Return integer sandbox lifetime covering episode, grading, and provisioning slack."""
        base = DEFAULT_TRAJECTORY_TIMEOUT_S if self.trajectory_timeout_s is None else self.trajectory_timeout_s
        return int(math.ceil(base + (self.grading_timeout_s or 0.0) + LIFETIME_SLACK_S))


def resolve_from_config(config) -> RolloutTimeouts:
    """Read and validate episode and grading budgets from trainer config."""
    agent_config = config.gen_actor_rollout_ref.rollout.agent
    raw_trajectory = agent_config.get("trajectory_timeout", DEFAULT_TRAJECTORY_TIMEOUT_S)
    raw_grading = agent_config.get("grading_timeout", None)
    return RolloutTimeouts(
        trajectory_timeout_s=None if raw_trajectory is None else float(raw_trajectory),
        grading_timeout_s=None if raw_grading is None else float(raw_grading),
    )
