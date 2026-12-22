"""Run one mini-SWE-agent task through its standard Python bindings."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from typing import Any

from omegaconf import DictConfig, OmegaConf
from psrl.sandbox.config import SandboxConfig, build_sandbox_factory
from psrl.sandbox.handle import SandboxFactory
from psrl.sandbox.sync import SyncSandboxHandle
from psrl.sandbox.types import Mount, SandboxCapacityError, SandboxSpec

from examples.mini_swe.grading.schema import GradingPlan
from examples.mini_swe.harness_adapter import MiniSWEAgentAdapter, MiniSWEAgentConfig, RunnerCancelled

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

psrl_logger = logging.getLogger(__name__)
logging.getLogger("minisweagent.environment").setLevel(logging.WARNING)

_DEFAULT_MEMORY_MB = 8 * 1024
_DEFAULT_LIFETIME_S = 7200
_MEMORY_UNITS_MB = {
    "k": 1 / 1024,
    "kb": 1 / 1024,
    "ki": 1 / 1024,
    "kib": 1 / 1024,
    "m": 1,
    "mb": 1,
    "mi": 1,
    "mib": 1,
    "g": 1024,
    "gb": 1024,
    "gi": 1024,
    "gib": 1024,
    "t": 1024 * 1024,
    "tb": 1024 * 1024,
    "ti": 1024 * 1024,
    "tib": 1024 * 1024,
}


def _silence_litellm() -> None:
    """Suppress LiteLLM's BadRequestError banner (print, not logging).

    LiteLLM's exception mapper always ``print``s
    ``Give Feedback / Get Help`` + ``LiteLLM.Info: ...`` unless
    ``litellm.suppress_debug_info`` is True. Logger level tweaks do nothing.
    """
    try:
        import litellm

        litellm.suppress_debug_info = True
    except Exception:
        pass
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)
    logging.getLogger("litellm").setLevel(logging.ERROR)


_PROXY_ENV_KEYS = [
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
]


def parse_duration_seconds(value: str | int | float | None) -> float | None:
    """Parse a compact MiniSWE duration into seconds."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([hms]?)", value.strip().lower())
    if match is None:
        raise ValueError(f"Invalid sandbox duration: {value!r}.")
    return float(match.group(1)) * {"h": 3600, "m": 60, "s": 1, "": 1}[match.group(2)]


def parse_memory_mb(value: str | int | float | None, *, default: int = _DEFAULT_MEMORY_MB) -> int:
    """Parse a container memory limit such as `30g` or `8192m` into MiB."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, (int, float)):
        mb = int(value)
        if mb <= 0:
            raise ValueError(f"Sandbox memory must be positive, got {value!r}.")
        return mb
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z]*)", value.strip().lower())
    if match is None or match.group(2) not in _MEMORY_UNITS_MB:
        raise ValueError(f"Invalid sandbox memory limit: {value!r}.")
    mb = max(1, int(float(match.group(1)) * _MEMORY_UNITS_MB[match.group(2)]))
    return mb


def _resolve_harness_sandbox_image(configured_image: str) -> str:
    """Prefer the pre-baked per-image derivative when present.

    Each SWE task uses its own per-problem base image (from the parquet's
    ``sandbox_overrides.environment.image``). ``bake_harness_image.sh`` derives
    ``psrl/swebench-harness:<sha12(base)>`` with leaked git metadata already
    purged. When absent, fall back to the base image plus runtime sanitization.
    """
    baked = f"psrl/swebench-harness:{_image_digest(configured_image)}"
    if _docker_image_exists(baked):
        return baked
    return configured_image


def _image_digest(reference: str) -> str:
    """Short deterministic digest of an image reference (matches the baker)."""
    return hashlib.sha256(reference.encode()).hexdigest()[:12]


@functools.lru_cache(maxsize=512)
def _docker_image_exists(reference: str) -> bool:
    """Whether ``reference`` is present in the local Docker daemon."""
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", reference],
            capture_output=True,
            timeout=10,
        )
    except Exception:
        return False
    return result.returncode == 0


def resolve_container_config(payload: dict[str, Any], *, grading: bool = False) -> dict[str, Any]:
    """Merge the shared container config with rollout- or grader-specific overrides."""
    sandbox_config = payload["runtime_config"]["sandbox_config"]
    settings = dict(sandbox_config["environment"])
    overrides = dict(sandbox_config.get("grader_environment" if grading else "rollout_environment", {}))
    if "env" in overrides:
        settings["env"] = {**dict(settings.get("env", {})), **dict(overrides.pop("env"))}
    settings.update(overrides)

    if not grading:
        observation = payload["observation"]
        if observation.get("use_preexisting_repo", True) and observation.get("preexisting_repo_name"):
            settings["cwd"] = f"/{observation['preexisting_repo_name']}"

    configured_forward_env = settings.get("forward_env", [])
    settings["forward_env"] = list(dict.fromkeys([*configured_forward_env, *_PROXY_ENV_KEYS]))
    return settings


def build_grader_sandbox_factory(
    sandbox_config: SandboxConfig | DictConfig | None,
    grader_resource_class: str | None = None,
) -> SandboxFactory:
    """Build a grader `SandboxFactory`, overriding `resource_class` when accepted."""
    if not grader_resource_class or sandbox_config is None:
        return build_sandbox_factory(sandbox_config)
    raw_options = (
        OmegaConf.to_container(sandbox_config.get("options", {}), resolve=True, throw_on_missing=True)
        if isinstance(sandbox_config, DictConfig)
        else dict(sandbox_config.options)
    )
    if isinstance(raw_options, dict) and "resource_class" in raw_options:
        raw_options["resource_class"] = grader_resource_class
        return build_sandbox_factory(SandboxConfig(adapter=sandbox_config.adapter, options=raw_options))
    return build_sandbox_factory(sandbox_config)


def build_sandbox_spec(
    payload: dict[str, Any],
    *,
    grading: bool = False,
    image: str | None = None,
    lifetime_s: int | None = None,
) -> SandboxSpec:
    """Map MiniSWE task data onto PSRL's `SandboxSpec`."""
    container_config = resolve_container_config(payload, grading=grading)
    observation = payload["observation"]
    cwd = str(container_config.get("cwd", "/testbed"))
    mounts: list[Mount] = []
    if not grading and not observation.get("use_preexisting_repo", True) and observation.get("repo_path"):
        mounts.append(Mount(str(observation["repo_path"]), "/testbed", read_only=False))
        cwd = "/testbed"

    task_id = str(observation.get("swe_task_id", "") or "")
    metadata = {"psrl.swe_task_id": task_id} if task_id else {}
    if grading and task_id:
        metadata["psrl.grader_task_id"] = f"{task_id}__eval"
    forward_env = container_config.get("forward_env", _PROXY_ENV_KEYS)
    sandbox_env = dict(container_config.get("env", {}))
    sandbox_env.update({key: os.environ[key] for key in forward_env if key in os.environ})

    sandbox_config = payload["runtime_config"]["sandbox_config"]
    resolved_image = image or _resolve_harness_sandbox_image(str(container_config["image"]))
    episode_base = str(payload.get("sandbox_prefix") or task_id or uuid.uuid4().hex)
    configured_timeout = parse_duration_seconds(container_config.get("container_timeout"))
    resolved_lifetime = int(lifetime_s or configured_timeout or _DEFAULT_LIFETIME_S)
    cpu_count = float(sandbox_config.get("sandbox_cpu_count") or 2.0)
    return SandboxSpec(
        image=resolved_image,
        episode_id=f"{episode_base}:{'grader' if grading else 'rollout'}",
        cpu_count=cpu_count,
        memory_mb=parse_memory_mb(container_config.get("memory")),
        lifetime_s=max(1, resolved_lifetime),
        persistent_shell=False,
        mounts=tuple(mounts),
        env=sandbox_env,
        metadata=metadata,
        workdir=cwd,
    )


def build_grader_spec(payload: dict[str, Any], *, lifetime_s: int | None = None) -> SandboxSpec | None:
    """Build the verifier spec when this task uses the fresh-container grader."""
    observation = payload["observation"]
    swe_image = str(observation.get("swe_problem_image", "") or "")
    if observation.get("swe_grader") != "swebench_fresh_container" or not swe_image:
        return None
    return build_sandbox_spec(payload, grading=True, image=swe_image, lifetime_s=lifetime_s)


def _build_model_config(payload: dict[str, Any]) -> dict[str, Any]:
    model_config = dict(payload["runtime_config"]["model"])
    model_kwargs = dict(payload["sampling_params"])
    top_k = model_kwargs.pop("top_k", None)
    if top_k is not None and int(top_k) >= 0:
        model_kwargs["extra_body"] = {"top_k": int(top_k)}
    extra_headers = dict(model_kwargs.get("extra_headers") or {})
    if payload.get("trajectory_id_strategy", "manual") == "manual":
        extra_headers["x-smg-tito-trajectory-id"] = "0"
    else:
        extra_headers.pop("x-smg-tito-trajectory-id", None)
    if extra_headers:
        model_kwargs["extra_headers"] = extra_headers
    else:
        model_kwargs.pop("extra_headers", None)
    model_kwargs.update(
        {
            "api_base": payload["base_url"],
            "api_key": "EMPTY",
            "timeout": payload["runtime_config"]["sandbox_config"]["rollout_turn_timeout"],
        }
    )
    model_config.update(
        {
            "model_name": payload["model"],
            "model_kwargs": model_kwargs,
            "cost_tracking": "ignore_errors",
        }
    )
    return model_config


def _grader_failure(swe_problem: dict[str, Any], error: str) -> dict[str, Any]:
    return {
        "policy_violated": False,
        "policy_reasons": [],
        "resolved": False,
        "apply_ok": False,
        "f2p_pass": 0,
        "f2p_total": len(swe_problem.get("FAIL_TO_PASS", [])),
        "p2p_pass": 0,
        "p2p_total": len(swe_problem.get("PASS_TO_PASS", [])),
        "timeout": False,
        "error": error,
        "elapsed_s": 0.0,
        "output_tail": "",
        "resolved_by": "grader_error",
    }


def grade_patch(
    payload: dict[str, Any],
    patch: str,
    sandbox: SyncSandboxHandle | None = None,
    *,
    grading_timeout_s: float | None = None,
) -> dict[str, Any] | None:
    """Grade one SWE patch through an existing `SyncSandboxHandle` or standalone Docker."""
    observation = payload["observation"]
    if not patch or observation.get("swe_grader") != "swebench_fresh_container":
        return None

    swe_problem = observation.get("swe_problem", {})
    swe_image = str(observation.get("swe_problem_image", "") or "")
    if not swe_problem or not swe_image:
        return _grader_failure(swe_problem, "missing_grader_input")

    try:
        from examples.mini_swe.swebench_grader import grade_fresh_container

        # `grader_kind` only selects the SWE-smith pre/post steps. Grading itself is
        # driven by the frozen eval script and the vendored parser.
        grader_kind = "smith" if observation.get("swe_restore_tests", False) else "verified"
        grader_config = resolve_container_config(payload, grading=True)
        return grade_fresh_container(
            swe_problem,
            patch,
            grader_kind,
            swe_image,
            grading_timeout_s,
            observation.get("swe_task_id", ""),
            str(grader_config.get("memory", "") or ""),
            sandbox=sandbox,
            grading_plan=GradingPlan.from_swe_problem(swe_problem),
        )
    except SandboxCapacityError:
        raise
    except Exception as exc:
        return _grader_failure(swe_problem, str(exc))


def run_agent(
    payload: dict[str, Any],
    sandbox: SyncSandboxHandle,
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run one task through mini-SWE-agent's standard Python bindings on `sandbox`."""
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models import get_model
    from psrl.utils.agent.overflow import PromptOverflowError, ensure_overflow_handling

    _silence_litellm()

    class _TimedAgent(DefaultAgent):
        """DefaultAgent that accumulates wall-clock model vs environment time."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.assistant_s = 0.0
            self.env_s = 0.0

        def query(self, *args: Any, **kwargs: Any) -> Any:
            t = time.perf_counter()
            try:
                return super().query(*args, **kwargs)
            finally:
                self.assistant_s += time.perf_counter() - t

        def execute_actions(self, *args: Any, **kwargs: Any) -> Any:
            t = time.perf_counter()
            try:
                return super().execute_actions(*args, **kwargs)
            finally:
                self.env_s += time.perf_counter() - t

    agent = None
    run_start = time.perf_counter()
    timing: dict[str, float] = {"prep_s": 0.0, "assistant_s": 0.0, "env_s": 0.0, "grading_s": 0.0, "elapsed_s": 0.0}
    try:
        container_config = resolve_container_config(payload)
        adapter_config = MiniSWEAgentConfig(
            image=str(container_config["image"]),
            cwd=str(container_config.get("cwd", "/testbed")),
            env=dict(container_config.get("env", {})),
            forward_env=list(container_config.get("forward_env", _PROXY_ENV_KEYS)),
            timeout=int(container_config.get("timeout", 30)),
        )
        harness = MiniSWEAgentAdapter(sandbox, adapter_config, cancel_event=cancel_event)
        model = get_model(config=_build_model_config(payload))
        ensure_overflow_handling(model)
        agent_config = dict(payload["runtime_config"]["agent"])
        agent_config["instance_template"] = agent_config.pop("problem_template")
        agent_config["step_limit"] = payload["max_turns"]
        agent_config["output_path"] = None
        timing["prep_s"] = time.perf_counter() - run_start
        agent = _TimedAgent(model, harness, **agent_config)
        result = agent.run(payload["task"])
        patch = result.get("submission", "") or ""
        return {
            "exit_status": result.get("exit_status", ""),
            "submission": patch,
            "timing": timing,
        }
    except RunnerCancelled:
        return {"exit_status": "cancelled", "submission": "", "timing": timing}
    except PromptOverflowError as exc:
        psrl_logger.warning("mini-SWE-agent stopped on context overflow: %s.", exc)
        return {"exit_status": "context_exceeded", "submission": "", "timing": timing}
    except Exception as exc:
        psrl_logger.warning("mini-SWE-agent task failed: %s.", exc, exc_info=True)
        return {"exit_status": "error", "submission": "", "error": str(exc), "timing": timing}
    finally:
        if agent is not None:
            timing["assistant_s"] = agent.assistant_s
            timing["env_s"] = agent.env_s
        timing["elapsed_s"] = time.perf_counter() - run_start
