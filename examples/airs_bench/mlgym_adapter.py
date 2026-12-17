"""Use MLGym's agent and step logic with a single persistent shell."""

from __future__ import annotations

import json
import shlex
from types import SimpleNamespace
from typing import Any

from mlgym.agent.base import BaseAgent
from mlgym.environment.env import EnvironmentArguments, MLGymEnv
from mlgym.environment.tasks import CSVSubmissionTasks, EvaluationFormatError, SubmissionNotFoundError
from psrl.environments.mlgym_env import AGENT_WORKSPACE, GRADE_SUBMISSION, INITIALIZE_SHELL, parse_evaluation
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import SandboxSetupError


class AirsBenchAgent(BaseAgent):
    """Let MLGym generate one action from the known initial workspace before the shell is ready."""

    _first_action: tuple[str, str, str] | None = None
    _initial_state = {"working_dir": AGENT_WORKSPACE, "open_file": "n/a"}

    def infer_first_action(self, env: PSRLMLGymEnv, observation: dict) -> None:
        """Use MLGym's prompt, history and format retries exactly once for the first turn."""
        self._env = env
        super().setup(env.task.args)
        self._first_action = super().forward(observation, env.get_available_actions(), json.dumps(self._initial_state))

    def setup(self, task_args: Any, init_model_stats: Any = None) -> None:
        # `BaseAgent.run` must keep the history and model statistics of an early first turn.
        if self._first_action is None:
            super().setup(task_args, init_model_stats)

    def forward(self, observation: str | None, available_actions: list[str], state: str) -> tuple[str, str, str]:
        if self._first_action is None:
            return super().forward(observation, available_actions, state)
        if json.loads(state) != self._initial_state:
            raise SandboxSetupError(f"Unexpected initial shell state {state!r}.")
        action, self._first_action = self._first_action, None
        return action


class AirsBenchTask(CSVSubmissionTasks):
    """Run the AIRS-Bench grader in the shell that produced the submission."""

    def evaluate(self) -> tuple[dict[str, float], str]:
        submission = self._get_submission_file()
        if submission is None:
            raise SubmissionNotFoundError("Write submission.csv before submitting.")
        output = self._communicate_with_handling(
            GRADE_SUBMISSION,
            error_msg="AIRS-Bench grading failed",
            timeout_duration=self.args.training_timeout,
        )
        try:
            return parse_evaluation(output), submission
        except ValueError as exc:
            raise EvaluationFormatError(f"Invalid AIRS-Bench grading output {output[-400:]!r}.") from exc


class PSRLMLGymEnv(MLGymEnv):
    """Bind MLGym to an existing episode without starting a local container."""

    def __init__(self, args: EnvironmentArguments, per_action_timeout_s: float):
        self._per_action_timeout_s = per_action_timeout_s
        super().__init__(args, devices=["cpu_0"])

    def _reset_container(self) -> None:
        """Leave container creation to the episode while MLGym loads the local task."""

    def attach(self, sandbox: SyncSandboxHandle) -> None:
        """Initialize the persistent shell before MLGym installs tools and reads the real state."""
        self._sandbox = sandbox
        self.container_name = self._sandbox.sandbox_id
        self.communicate_with_handling(
            f"{INITIALIZE_SHELL} && mkdir -p {self.workspace_dir}/commands"
            f" && export PATH={self.workspace_dir}/commands:$PATH",
            error_msg="The sandbox must provide Bash and the mlgym_generic environment",
        )
        self.container = SimpleNamespace(pid=int(self._communicate("echo $$").strip()))

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Initialize the task using the image dependencies and read-only mounts."""
        self.current_step = 0
        self.task = AirsBenchTask(
            seed=self.seed if seed is None else seed,
            args=self.task_args,
            task_workspace=str(self.task_workspace),
            _communicate=self.communicate,
            _communicate_with_handling=self.communicate_with_handling,
        )
        self.task.setup()
        return {"observation": None}, {}

    def add_commands(self, commands: list[dict[str, Any]]) -> None:
        """Install MLGym tools in the episode's sandbox."""
        for command in commands:
            path = str(self.workspace_dir / "commands" / command["name"])
            data = command["contents"].encode()
            kind = command["type"]
            if kind == "script":
                # Uploaded files can have a different owner from the shell user.
                source_path = f"{path}.src"
                self._sandbox.write_bytes(source_path, data)
                install = f"install -m 755 {shlex.quote(source_path)} {shlex.quote(path)}"
            elif kind in ("source_file", "utility"):
                self._sandbox.write_bytes(path, data)
                if kind == "utility":
                    continue
                install = f"source {shlex.quote(path)}"
            else:
                raise ValueError(f"Unknown MLGym tool type {kind!r}.")
            self.communicate_with_handling(install, error_msg=f"Failed to install {path!r}")

    def _check_syntax(self, input: str) -> tuple[str, bool]:
        # Agent commands can contain their own heredocs with the same delimiter as MLGym's checker.
        output = self._communicate(f"{self.bash_path} -n -c {shlex.quote(input)}")
        return output, self.returncode == 0

    def _communicate(
        self,
        input: str,
        timeout_duration: float = 25,
        no_output_timeout_duration: float = 25,
    ) -> str:
        # Keep heredocs and trailing newlines together in a single shell command.
        result = self._sandbox.exec(
            f"eval {shlex.quote(input)}",
            timeout_s=min(float(timeout_duration), self._per_action_timeout_s),
            silence_timeout_s=float(no_output_timeout_duration),
        )
        self.returncode = result.exit_code
        return result.stdout + result.stderr

    def interrupt(self) -> str:
        """The session stops the command before reporting a recoverable timeout."""
        return ""

    def reset_container(self) -> None:
        """Require a fresh episode after the persistent shell fails."""
        raise RuntimeError("A failed shell cannot be replaced during an episode.")

    def close(self) -> None:
        """Only the episode can release the handle."""
