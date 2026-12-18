"""Verify that a Ray reward actor sees the original files and terminal server."""

import asyncio
import json
import os
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest
import ray
from omegaconf import OmegaConf
from psrl.sandbox.config import DEFAULT_SANDBOX_CONFIG, build_sandbox_factory
from psrl.sandbox.types import SandboxStatus
from psrl.workers.reward.reward_loop.harbor import HarborRewardLoop
from verl.utils import tensordict_utils as tu

pytestmark = pytest.mark.integration


@pytest.fixture
def local_cluster():
    if not os.environ.get("PSRL_P3B_ENDPOINT") or not os.environ.get("HARBOR_TEST_IMAGE"):
        pytest.skip("Set PSRL_P3B_ENDPOINT and HARBOR_TEST_IMAGE to use a live P3B service.")
    if ray.is_initialized():
        pytest.skip("Run the live sandbox test in a separate process with a local Ray cluster.")
    with TemporaryDirectory() as directory:
        ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False, _temp_dir=directory)
        try:
            yield
        finally:
            ray.shutdown()


async def test_shared_verifier_on_live_sandbox(local_cluster, harbor_task_root, harbor_runtime):
    from examples.harbor.environment import bind_environment
    from examples.harbor.task import load_task, sandbox_spec

    root = harbor_task_root
    directory = root / "sample"
    image = json.dumps(os.environ["HARBOR_TEST_IMAGE"])
    (directory / "task.toml").write_text(f"[environment]\ndocker_image = {image}\ncpus = 1\nmemory_mb = 1024\n")
    (directory / "tests/test.sh").write_text(
        "#!/bin/bash\n"
        "score=0\n"
        'if test "$(cat state)" = ready && tmux has-session -t psrl; then score=1; fi\n'
        'echo "$score" > /logs/verifier/reward.txt\n'
    )
    task = load_task(root, "sample")
    create_sandbox = build_sandbox_factory(OmegaConf.load(DEFAULT_SANDBOX_CONFIG))
    config = OmegaConf.create({})

    @ray.remote(num_cpus=0)
    def grade(request):
        async def verify():
            handle = tu.get(request, "reward_sandbox")[0]
            try:
                return await HarborRewardLoop(config, None, None, task_root=str(root)).run_single(request)
            finally:
                await handle.terminate()

        return asyncio.run(verify())

    episode_id = uuid4().hex
    handle = await create_sandbox(sandbox_spec(task, episode_id, harbor_runtime))
    try:
        async with bind_environment(task, handle) as environment:
            await environment.start()
            result = await environment.exec("echo ready > state && tmux new-session -d -s psrl")
            assert result.return_code == 0, f"Failed to set up the terminal. Error {result.stderr!r}."
        fields = {
            "episode_id": episode_id,
            "sandbox_id": handle.sandbox_id,
            "task_path": "sample",
            "reward_key": "reward",
        }
        request = tu.get_tensordict({"tool_extra_fields": [fields]})
        tu.assign_non_tensor_stack(request, "reward_sandbox", [handle])
        reward = await grade.remote(request)
        assert reward["reward_score"] == 1, "The worker must see both the file and the live tmux session."
        assert await handle.status() is SandboxStatus.TERMINATED, "The verifier must release the original sandbox."
    except BaseException:
        await handle.terminate()
        raise
