"""Command harness: run a workspace script that drives its own agent runtime."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import PurePosixPath

from psrl.workers.agent_loop.harness.base import Harness, HarnessRuntime
from psrl.workers.agent_loop.harness.codex import CodexHarness


class CommandHarness(Harness):
    """Run one command inside the sandbox while routing model calls through TITO."""

    def config_dir(self) -> str | None:
        if not self.config.codex_config:
            return None
        return str(PurePosixPath(self.config.home_dir) / ".codex")

    async def prepare(self, runtime: HarnessRuntime) -> None:
        directories = [d for d in (self._log_dir, self.config_dir()) if d]
        mkdir = "mkdir -p " + " ".join(shlex.quote(d) for d in directories)
        await self.sandbox.exec(mkdir, timeout_s=60)
        await self._prepare(runtime)

    async def _prepare(self, runtime: HarnessRuntime) -> None:
        if self.config.codex_config:
            codex = CodexHarness(replace(self.config, kind="codex"), self.sandbox)
            await codex._prepare(runtime)

    def build_command(self, prompt: str, runtime: HarnessRuntime) -> Sequence[str]:
        args = [str(item) for item in self.config.args]
        if args:
            return [self.config.executable, *args]
        return [self.config.executable, "-c", prompt]

    def build_env(self, runtime: HarnessRuntime) -> Mapping[str, str]:
        env = {**self.config.env, **self.inherited_proxy_env()}
        if self.config.codex_config:
            env["HOME"] = self.config.home_dir
            env["CODEX_HOME"] = str(self.config_dir())
            env["OPENAI_API_KEY"] = runtime.session_id
        return self.callback_no_proxy(runtime, env)
