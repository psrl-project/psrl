"""
Synchronous MLGym agent invocation, called from the agent loop's thread pool.

MLGym sends model requests to a TITO session and environment commands to the
episode's persistent sandbox.
"""

from __future__ import annotations

import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def _ensure_mlgym_importable(mlgym_repo: str) -> None:
    """Put the read-only MLGym checkout on `sys.path` exactly once."""
    if mlgym_repo and mlgym_repo not in sys.path:
        sys.path.insert(0, mlgym_repo)


def build_mlgym_model_config(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Build MLGym model arguments that route generation through a PSRL session.

    MLGym's LiteLLM backend forwards `host_url` to litellm as `api_base`, so pointing
    it at the session URL is all that is required for TITO to observe every turn.

    Args:
        payload (dict[str, Any]): Runner payload with `base_url`, `model`,
            `sampling_params`, and `trajectory_id_strategy`.

    Returns:
        dict[str, Any]: Keyword arguments for MLGym's model construction.
    """
    sampling = dict(payload["sampling_params"])
    top_k = sampling.pop("top_k", None)

    completion_kwargs: dict[str, Any] = {
        # The local session router needs no credentials. Keep LiteLLM from reading a worker API key.
        "api_key": "EMPTY",
        # MLGym asks LiteLLM to price each reply, including locally served checkpoints.
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "max_tokens": int(sampling.get("max_tokens", 4096)),
        "logprobs": True,
        "top_logprobs": 1,
    }
    if top_k is not None and int(top_k) >= 0:
        completion_kwargs["extra_body"] = {"top_k": int(top_k)}
    if payload.get("trajectory_id_strategy", "manual") == "manual":
        completion_kwargs["extra_headers"] = {"x-smg-tito-trajectory-id": "0"}

    return {
        "model_name": f"litellm:openai/{payload['model']}",
        "host_url": payload["base_url"],
        "temperature": float(sampling.get("temperature", 1.0)),
        "top_p": float(sampling.get("top_p", 1.0)),
        "completion_kwargs": completion_kwargs,
    }


def collect_scores_from_info(
    info: Any,
    submit_count: int,
    validate_count: int,
) -> dict[str, Any]:
    """
    Extract graded scores from MLGym's `AgentInfo`.

    `AgentInfo.score` is a list because MLGym appends one entry per submit or
    validate call. The reward function consumes the last entry.

    Args:
        info (Any): MLGym `AgentInfo`.
        submit_count (int): Observed submit actions.
        validate_count (int): Observed validate actions.

    Returns:
        dict[str, Any]: Fields merged into `extra_info` for the reward function.
    """
    scores = list(getattr(info, "score", []) or [])
    return {
        "airs_scores": scores,
        "airs_submit_count": submit_count,
        "airs_validate_count": validate_count,
    }


class MLGymEpisode:
    """Keep the same MLGym agent, history and environment for one attempt."""

    def __init__(self, payload: dict[str, Any]) -> None:
        runtime_config = payload["runtime_config"]
        _ensure_mlgym_importable(runtime_config.mlgym_repo)

        from mlgym.agent.base import AgentArguments
        from mlgym.backend.base import ModelArguments
        from mlgym.environment.env import EnvironmentArguments

        from examples.airs_bench.mlgym_adapter import AirsBenchAgent, PSRLMLGymEnv

        env_args = EnvironmentArguments(
            image_name=runtime_config.image,
            max_steps=int(payload["max_turns"]),
            task_config_path=Path(runtime_config.data_root).resolve() / "airs_configs" / payload["task_config_path"],
            verbose=False,
            cache_baseline_scores=False,
        )
        self.env = PSRLMLGymEnv(env_args, per_action_timeout_s=runtime_config.per_action_timeout_s)
        agent_args = AgentArguments(
            model=ModelArguments(**build_mlgym_model_config(payload)),
            agent_config_path=runtime_config.agent_config_path,
        )
        self.agent = AirsBenchAgent("primary", agent_args)
        self.observation, _ = self.env.reset()

    def infer_first_action(self) -> None:
        """Generate the first action without touching the remote shell."""
        self.agent.infer_first_action(self.env, self.observation)

    def run(self) -> dict[str, Any]:
        """Execute the agent after the shell and any early action are ready."""
        # MLGym writes files keyed by task name, which concurrent episodes may share.
        with closing(self.env), TemporaryDirectory(prefix="mlgym-") as trajectory_dir:
            info, trajectory = self.agent.run(
                env=self.env,
                observation=self.observation,
                traj_dir=Path(trajectory_dir),
                return_type="info_trajectory",
            )

        submit_count = sum(1 for step in trajectory if "submit" in str(step.get("action", "")))
        validate_count = sum(1 for step in trajectory if "validate" in str(step.get("action", "")))
        return {
            **collect_scores_from_info(info, submit_count, validate_count),
            "exit_status": info.exit_status or "exit_error",
            "airs_eval_error": "",
            "turns": len(trajectory),
        }
