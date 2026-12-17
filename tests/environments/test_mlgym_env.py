import pytest
import yaml
from examples.airs_bench.config import build_runtime_config
from psrl.environments.mlgym_env import (
    assert_default_history_processor,
    build_sandbox_spec,
)
from psrl.sandbox.types import SandboxSpec


@pytest.mark.cpu_test
def test_runtime_config_defaults_are_sane():
    config = build_runtime_config(None)

    assert config.image, "A default sandbox image must be set."
    assert config.per_action_timeout_s >= 3600.0, "Per-action timeout must cover MLGym's 3600s training_timeout."
    assert config.max_observation_chars > 0, "Observation truncation must be on by default."


@pytest.mark.cpu_test
def test_runtime_config_merges_overrides():
    config = build_runtime_config({"sandbox_memory_mb": 65536, "sandbox_cpus": 16.0})

    assert config.sandbox_memory_mb == 65536, "Memory must remain in MiB."
    assert config.sandbox_cpus == 16.0, "The CPU request must survive the merge."


@pytest.mark.cpu_test
def test_build_sandbox_spec_mounts_prepared_task_data_read_only(tmp_path):
    task_dir = tmp_path / "airs_configs" / "data" / "t1"
    task_dir.mkdir(parents=True)
    (task_dir / "evaluate.py").touch()
    config = build_runtime_config({"data_root": str(tmp_path)})
    spec = build_sandbox_spec(
        config,
        dataset_data_path="airs_prepared/GraphRegressionZincMae",
        task_id="t1",
        episode_id="ep-1",
    )

    assert isinstance(spec, SandboxSpec), "The environment must emit a service-independent request."
    assert spec.image == config.image, "The request must select the task image."
    assert spec.memory_mb == 32768, "The memory request must use MiB."
    assert spec.cpu_count == config.sandbox_cpus, "The CPU request must match the recipe."
    assert all(mount.read_only for mount in spec.mounts), "Task data and grading code must be read only."
    assert "airs_prepared" in spec.mounts[0].source, "The sandbox must mount the prepared data."
    assert spec.mounts[1].source == str(task_dir / "evaluate.py"), "The grader must come from the task directory."
    assert spec.metadata["psrl.airs_task_id"] == "t1", "Metadata must identify the task."


@pytest.mark.cpu_test
def test_build_sandbox_spec_scopes_the_handle_to_one_episode():
    config = build_runtime_config({"episode_timeout_s": 15.5})
    spec = build_sandbox_spec(
        config,
        dataset_data_path="airs_prepared/SomeTask",
        task_id="SomeTask",
        episode_id="ep-7",
    )

    assert spec.episode_id == "ep-7", "One attempt must identify one sandbox."
    assert spec.persistent_shell, "Shell state must carry across commands."
    assert spec.lifetime_s == 16, "The sandbox lifetime must cover the entire episode."


@pytest.mark.cpu_test
def test_assert_default_history_processor_accepts_the_correct_value(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"history_processor": "DefaultHistoryProcessor"}))

    assert_default_history_processor(str(path))  # must not raise


@pytest.mark.cpu_test
def test_assert_default_history_processor_rejects_last5(tmp_path):
    """Last5Observations rewrites history in place, which corrupts TITO data."""
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"history_processor": "Last5Observations"}))

    with pytest.raises(ValueError, match="DefaultHistoryProcessor"):
        assert_default_history_processor(str(path))


@pytest.mark.cpu_test
def test_assert_default_history_processor_rejects_a_missing_key(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump({"system_template": "hello"}))

    with pytest.raises(ValueError, match="history_processor"):
        assert_default_history_processor(str(path))


@pytest.mark.cpu_test
def test_shipped_agent_config_pins_default_history_processor():
    """Guard the real config file, not just the checker."""
    assert_default_history_processor("examples/airs_bench/agent_config.yaml")
