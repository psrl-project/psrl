"""Task contract consumed by the generic harness agent loop."""

from dataclasses import dataclass
from typing import Generic, TypeVar

from psrl.sandbox import SandboxSpec, SnapshotKind

TaskStateT = TypeVar("TaskStateT")


@dataclass(frozen=True)
class HarnessTaskContext(Generic[TaskStateT]):
    """Immutable task description with opaque task-specific state."""

    state: TaskStateT
    prompt: str
    sandbox_spec: SandboxSpec
    backend: str | None = None
    clean_sandbox_spec: SandboxSpec | None = None
    collect_resource_metrics: bool = False
    runtime_mount_target: str | None = None


def clean_snapshot_compatible(task: HarnessTaskContext, kind: SnapshotKind | None = None) -> bool:
    """Return whether a rollout snapshot can safely seed the task's clean grader sandbox."""
    clean_spec = task.clean_sandbox_spec
    if not (task.sandbox_spec.state_policy.enabled and clean_spec is not None and clean_spec.state_policy.enabled):
        return False
    effective_rollout_mounts = [m for m in task.sandbox_spec.mounts if m.target != task.runtime_mount_target]
    if effective_rollout_mounts != list(clean_spec.mounts):
        return False
    if kind == SnapshotKind.FILESYSTEM:
        return True
    return task.sandbox_spec.resources == clean_spec.resources and task.sandbox_spec.source == clean_spec.source
