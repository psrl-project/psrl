"""Concise regression checks for the math_rl recipe on SandboxHandle and typed harnesses."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from examples.math_rl import agent_loop as loop_mod
from examples.math_rl import rethlas_harness as _rethlas_harness  # noqa: F401
from examples.math_rl.agent_loop import MathHarnessAgentLoop, MathHarnessArtifact, MathHarnessTaskState
from examples.math_rl.reward import compute_score
from examples.math_rl.verifier import Verdict, VerifierConfig, VerifierError
from examples.math_rl.verifier_gateway import get_verifier_gateway, reset_verifier_gateways
from omegaconf import OmegaConf
from psrl.workers.agent_loop.harness import CodexConfig, CommandConfig, HarnessTaskContext, parse_harness_config
from psrl.workers.agent_loop.loops.utils import TerminateReason

pytestmark = pytest.mark.cpu_test


def test_math_harness_yaml_parses_typed_configs(monkeypatch):
    monkeypatch.setenv("MATH_RL_VERIFIER_URL", "http://127.0.0.1:8091/verify")
    monkeypatch.setenv("MATH_RL_VERIFIER_VERSION", "V3")
    entries = OmegaConf.load(Path(__file__).resolve().parents[2] / "examples/math_rl/config/math_harness_config.yaml")
    by_name = {entry["name"]: parse_harness_config(entry["harness"]) for entry in entries}
    assert isinstance(by_name["math_codex"], CodexConfig)
    assert isinstance(by_name["math_rethlas"], CommandConfig) and by_name["math_rethlas"].codex_config is True


@pytest.mark.asyncio
async def test_math_loop_grade_result_parallel_request_uids_and_gateway_lock(monkeypatch):
    loop = MathHarnessAgentLoop.__new__(MathHarnessAgentLoop)
    loop.verifier_config = VerifierConfig(
        endpoint="http://127.0.0.1:8091/verify",
        verifier_harness_version="V3",
        model="test-verifier",
        cache_size=0,
    )
    loop.runtime_in_image = True
    loop._harness_cls = SimpleNamespace(needs_runtime_mount=True)
    loop.harness_config = SimpleNamespace(home_dir="/root")
    loop.sandbox_env = {}
    loop.image = "math-rl-codex:local"
    loop.workdir = "/workspace"
    loop.memory = "8g"
    loop.container_timeout = "2h"
    loop.cpu_count = 2.0
    assert loop.should_mount_runtime() is False

    # Parallel GRPO rollouts of the same problem must carry distinct request_uid values.
    t1 = await loop.prepare_harness_task({"uid": "req-1", "extra_info": {"uid": "opp_42", "problem": "Prove 1+1=2."}})
    t2 = await loop.prepare_harness_task({"uid": "req-2", "extra_info": {"uid": "opp_42", "problem": "Prove 1+1=2."}})
    assert t1.state.uid == t2.state.uid == "opp_42"
    assert t1.state.request_uid != t2.state.request_uid
    assert t1.sandbox_spec.episode_id != t2.sandbox_spec.episode_id

    # Concurrent get_verifier_gateway calls must serialize and return one shared server.
    try:
        g1, g2 = await asyncio.gather(
            get_verifier_gateway(loop.verifier_config),
            get_verifier_gateway(loop.verifier_config),
        )
        assert g1 is g2
    finally:
        await reset_verifier_gateways()

    task = HarnessTaskContext(
        state=MathHarnessTaskState(
            uid="p1", request_uid="req-1", problem="Prove 1+1=2.", solution_path="/workspace/solution.md"
        ),
        prompt="Prove 1+1=2.",
        sandbox_spec=SimpleNamespace(workdir="/workspace"),
    )

    async def _fail(*args, **kwargs):
        raise VerifierError("backend unavailable")

    monkeypatch.setattr(loop_mod, "evaluate_proof", _fail)
    err_grade = await loop.finalize_harness_task(
        task, MathHarnessArtifact(solution="proof", source="solution_file", chars=5), {}, 10.0
    )
    assert err_grade.terminate_reason is TerminateReason.VERIFIER_ERROR
    assert err_grade.reward_info["verifier_graded"] is False

    async def _pass(*args, **kwargs):
        return Verdict(verdict="7", reason="complete", duration_s=0.1, proof_sha256="abc")

    monkeypatch.setattr(loop_mod, "evaluate_proof", _pass)
    ok_grade = await loop.finalize_harness_task(
        task, MathHarnessArtifact(solution="proof", source="solution_file", chars=5), {}, 10.0
    )
    assert ok_grade.terminate_reason is None
    scored = compute_score("math_rl", "", None, extra_info=ok_grade.reward_info)
    assert scored["score"] == pytest.approx(1.0) and scored["grading_failed"] == 0.0
