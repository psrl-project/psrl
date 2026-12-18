import pytest
from omegaconf import OmegaConf


@pytest.fixture
def harbor_task_root(tmp_path):
    task_dir = tmp_path / "sample"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    (task_dir / "tests/test.sh").write_text("echo 0 > /logs/verifier/reward.txt\n")
    (task_dir / "instruction.md").write_text("Write the result.")
    (task_dir / "task.toml").write_text(
        """version = "1.0"
[environment]
docker_image = "task:test"
workdir = "/app"
memory_mb = 512
cpus = 1.5
storage_mb = 8192
build_timeout_sec = 5
[environment.env]
TEST = "agent"
[agent]
timeout_sec = 20
[verifier]
timeout_sec = 10
[verifier.env]
TEST = "verifier"
"""
    )
    return tmp_path


@pytest.fixture
def harbor_runtime():
    return OmegaConf.create(
        {
            "default_agent_timeout_s": 600,
            "sandbox_grace_s": 30,
            "max_tokens_per_turn": 512,
        }
    )


@pytest.fixture
def harbor_task(harbor_task_root):
    from examples.harbor.task import load_task

    return load_task(harbor_task_root, "sample")
