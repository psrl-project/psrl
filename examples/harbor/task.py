"""Load a Harbor task and translate its requirements into a PSRL sandbox request."""

import math
from pathlib import Path

from harbor.models.task.config import NetworkMode, TaskOS, VerifierEnvironmentMode
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_task_verifier_mode
from harbor.utils.env import resolve_env_vars
from omegaconf import DictConfig
from psrl.sandbox.types import SandboxCapabilityError, SandboxSpec

ROOT_USERS = (None, 0, "0", "root")


def load_task(task_root: str | Path, task_path: str) -> Task:
    """Load a materialized task from the trusted tree on either worker."""
    root = Path(task_root).resolve(strict=True)
    relative = Path(task_path)
    directory = (root / relative).resolve()
    if relative.is_absolute() or not directory.is_relative_to(root):
        raise ValueError(f"Task path {task_path!r} must be relative to the configured task root.")
    task = Task(directory)
    config = task.config
    env = config.environment
    if task.has_steps or resolve_task_verifier_mode(config) != VerifierEnvironmentMode.SHARED:
        raise SandboxCapabilityError("Harbor requires a single instruction and a shared verifier.")
    if env.os != TaskOS.LINUX or not env.docker_image:
        raise SandboxCapabilityError("Harbor on P3B requires a prebuilt Linux image.")
    if any(
        (task.paths.environment_dir / name).exists()
        for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
    ):
        raise SandboxCapabilityError("P3B cannot start Docker Compose services.")
    if env.gpus or env.tpu or env.mcp_servers or env.skills_dir or config.verifier.collect:
        raise SandboxCapabilityError(
            "P3B does not support task accelerators, MCP servers, skills or service collection."
        )
    if env.network_mode != NetworkMode.PUBLIC or any(
        phase.network_mode not in (None, NetworkMode.PUBLIC) for phase in (config.agent, config.verifier)
    ):
        raise SandboxCapabilityError("P3B cannot enforce restricted Harbor network policies.")
    if any(phase.user not in ROOT_USERS for phase in (config.agent, config.verifier)):
        raise SandboxCapabilityError("P3B requires the image to run the agent and verifier as root.")
    return task


def agent_timeout(task: Task, options: DictConfig) -> float:
    """Apply the task budget or the configured default for tasks without a time limit."""
    value = task.config.agent.timeout_sec
    return float(options.default_agent_timeout_s if value is None else value)


def sandbox_spec(task: Task, episode_id: str, options: DictConfig) -> SandboxSpec:
    """Cover setup, interaction, reward queueing and verification with one lifetime."""
    env = task.config.environment
    budgets = (env.build_timeout_sec, agent_timeout(task, options), task.config.verifier.timeout_sec)
    if any(not math.isfinite(t) or t <= 0 for t in budgets) or options.sandbox_grace_s < 0:
        raise ValueError("Harbor timeouts must be positive and sandbox grace cannot be negative.")
    return SandboxSpec(
        image=env.docker_image,
        episode_id=episode_id,
        cpu_count=env.cpus if env.cpus is not None else 1,
        memory_mb=env.memory_mb if env.memory_mb is not None else 2048,
        disk_mb=env.storage_mb,
        workdir=env.workdir,
        env=resolve_env_vars(env.env),
        lifetime_s=math.ceil(sum(budgets) + options.sandbox_grace_s),
        persistent_shell=False,
        metadata={"harbor_task": task.name},
    )
