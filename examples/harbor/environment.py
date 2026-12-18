"""Expose a borrowed PSRL sandbox to Harbor without transferring its lifetime."""

import asyncio
import io
import shlex
import tarfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentResourceCapabilities
from harbor.models.task.task import Task
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import SandboxCapabilityError, SandboxError

from examples.harbor.task import ROOT_USERS


def _pack(source: Path) -> bytes:
    """Preserve the modes of the files selected by Harbor for the verifier."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        for path in source.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Cannot upload a link or special file at {path.name!r}.")
            archive.add(path, arcname=path.relative_to(source), recursive=False)
    return data.getvalue()


def _unpack(data: bytes, target: Path) -> None:
    """Only extract regular files and directories under the private trial directory."""
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for entry in archive:
            if (
                not (entry.isdir() or entry.isfile())
                or Path(entry.name).is_absolute()
                or ".." in Path(entry.name).parts
            ):
                raise ValueError(f"Unsafe sandbox archive entry {entry.name!r}.")
            archive.extract(entry, target, filter="data")


class P3BEnvironment(BaseEnvironment):
    """Bind one phase of a Harbor task to an already allocated P3B sandbox."""

    def __init__(self, task: Task, handle: SandboxHandle, paths: TrialPaths):
        self._handle: SandboxHandle | None = handle
        super().__init__(
            environment_dir=task.paths.environment_dir,
            environment_name=task.short_name,
            session_id=handle.sandbox_id,
            trial_paths=paths,
            task_env_config=task.config.environment,
            network_policy=task.config.environment.resolve_baseline(),
        )

    @staticmethod
    def type() -> str:
        return "p3b"

    @classmethod
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        return EnvironmentResourceCapabilities(cpu_limit=True, memory_limit=True, fractional_cpus=True)

    def _validate_definition(self) -> None:
        if not self.task_env_config.docker_image:
            raise SandboxCapabilityError("P3B requires a prebuilt image.")

    @property
    def handle(self) -> SandboxHandle:
        if self._handle is None:
            raise RuntimeError("The Harbor environment has been detached.")
        return self._handle

    async def start(self, force_build: bool = False) -> None:
        """Prepare the sandbox once before the agent runs."""
        if force_build:
            raise SandboxCapabilityError("P3B cannot build a task image.")
        paths = EnvironmentPaths()
        await self._checked_exec('test "$(id -u)" = 0 && command -v bash && command -v tar')
        result = await self.ensure_dirs([paths.agent_dir, paths.verifier_dir, paths.artifacts_dir])
        if result and result.return_code != 0:
            raise SandboxError(f"Failed to prepare Harbor log directories. Error {result.stderr!r}.")
        await self.run_healthcheck()

    async def stop(self, delete: bool = False) -> None:
        """Detach this worker. Only the owner of the handle can release its sandbox."""
        self._handle = None

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._resolve_user(user) not in ROOT_USERS:
            raise SandboxCapabilityError("P3B cannot switch users during a command.")
        result = await self.handle.exec(
            f"bash -c {shlex.quote(command)}",
            cwd=cwd,
            env=self._merge_env(env),
            timeout_s=timeout_sec,
        )
        return ExecResult(stdout=result.stdout, stderr=result.stderr, return_code=result.exit_code)

    async def _checked_exec(self, command: str) -> None:
        result = await self.handle.exec(command)
        if result.exit_code != 0:
            raise SandboxError(
                f"Sandbox preparation or transfer failed with exit code {result.exit_code}. Error {result.stderr!r}."
            )

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        data = await asyncio.to_thread(Path(source_path).read_bytes)
        await self.handle.write_bytes(target_path, data)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        data = await self.handle.read_bytes(source_path)
        path = Path(target_path)
        path.parent.mkdir(exist_ok=True, parents=True)
        await asyncio.to_thread(path.write_bytes, data)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        archive = f"/tmp/psrl-{uuid4().hex}.tar"
        target = shlex.quote(target_dir)
        try:
            await self.handle.write_bytes(archive, await asyncio.to_thread(_pack, Path(source_dir)))
            await self._checked_exec(f"mkdir -p -- {target} && tar -xf {archive} -C {target}")
        finally:
            await self.handle.exec(f"rm -f -- {archive}")

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        archive = f"/tmp/psrl-{uuid4().hex}.tar"
        try:
            await self._checked_exec(f"tar -cf {archive} -C {shlex.quote(source_dir)} .")
            data = await self.handle.read_bytes(archive)
        finally:
            await self.handle.exec(f"rm -f -- {archive}")
        await asyncio.to_thread(_unpack, data, Path(target_dir))


@asynccontextmanager
async def bind_environment(task: Task, handle: SandboxHandle) -> AsyncIterator[P3BEnvironment]:
    """Create private Harbor output paths for the current worker and phase."""
    with TemporaryDirectory(prefix="psrl-harbor-") as directory:
        paths = TrialPaths(trial_dir=Path(directory))
        paths.mkdir()
        environment = P3BEnvironment(task, handle, paths)
        try:
            yield environment
        finally:
            await environment.stop()
