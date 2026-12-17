from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from examples.airs_bench import scripted_episode
from examples.airs_bench.scripted_episode import SCRIPTED_ACTIONS
from omegaconf import OmegaConf
from psrl.sandbox.handle import SandboxHandle
from psrl.sandbox.types import ExecResult


@pytest.mark.cpu_test
def test_scripted_actions_end_with_a_submission():
    joined = " ".join(SCRIPTED_ACTIONS)

    assert "submission.csv" in joined, "The scripted sequence must produce a submission."
    assert any(action.startswith("cd ") for action in SCRIPTED_ACTIONS), (
        "The sequence must exercise shell state persistence with a cd."
    )


@pytest.mark.cpu_test
def test_scripted_actions_exercise_state_persistence():
    """A later action relies on the cwd set by an earlier one, which docker exec cannot do."""
    cd_index = next(i for i, action in enumerate(SCRIPTED_ACTIONS) if action.startswith("cd "))
    relative_index = next(i for i, action in enumerate(SCRIPTED_ACTIONS) if action == "ls -la submission.csv")

    assert relative_index > cd_index, (
        "A relative-path action must come after the cd so persistence is actually tested."
    )


@pytest.mark.cpu_test
async def test_scripted_check_uses_selected_service_and_training_requirements(tmp_path, monkeypatch):
    service = tmp_path / "service.yaml"
    service.write_text("adapter: trial.Adapter\noptions: {pool: small}\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("- name: mlgym_agent\n  runtime: {sandbox_cpus: 1.5, sandbox_memory_mb: 2048}\n")
    monkeypatch.setattr(scripted_episode, "DEFAULT_LOOP_CONFIG", recipe)
    session = Mock(spec=SandboxHandle)
    session.exec.return_value = ExecResult(0, '--- EVALUATION RESULT ---{"Accuracy": 0.3}')
    specs = []
    released = Mock()

    @asynccontextmanager
    async def open_sandbox(spec):
        specs.append(spec)
        try:
            yield session
        finally:
            released()

    build = Mock(return_value=open_sandbox)
    monkeypatch.setattr(scripted_episode, "build_sandbox_factory", build)
    await scripted_episode._main_async("task", service)

    assert build.call_args.args[0] == OmegaConf.load(service), "The scripted check must load the chosen service."
    (spec,) = specs
    assert (spec.cpu_count, spec.memory_mb) == (1.5, 2048), "The scripted check must use the training limits."
    assert session.exec.await_count == len(SCRIPTED_ACTIONS) + 3, (
        "Setup, actions, check and grading share one session."
    )
    session.write_bytes.assert_awaited_once()
    released.assert_called_once_with()
