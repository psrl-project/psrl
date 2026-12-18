"""Exercise Harbor's task parser and P3B file and command contracts."""

import io
import tarfile
from unittest.mock import AsyncMock

import pytest
from psrl.sandbox.types import ExecResult, SandboxCapabilityError, SandboxError

pytest.importorskip("harbor")
from examples.harbor.environment import _pack, _unpack, bind_environment
from examples.harbor.prepare_data import build_rows
from examples.harbor.task import load_task, sandbox_spec

pytestmark = pytest.mark.cpu_test


def test_task_and_dataset_contract(harbor_task, harbor_task_root, harbor_runtime):
    spec = sandbox_spec(harbor_task, "one", harbor_runtime)
    assert spec.image == "task:test", "The task selects a prebuilt image."
    assert (spec.cpu_count, spec.memory_mb, spec.disk_mb) == (1.5, 512, 8192), "All resource requests must survive."
    assert spec.lifetime_s == 65, "The lifetime must include both phases and queueing."
    assert not spec.persistent_shell, "Terminus owns a tmux session."
    assert spec.workdir == "/app" and spec.env == {"TEST": "agent"}, "Apply the task environment at creation."
    row = build_rows(harbor_task_root, ["sample"], "score")[0]
    assert row["extra_info"] == {"task_path": "sample", "reward_key": "score", "index": 0}, "Keep task paths portable."
    assert row["prompt"] == [{"role": "user", "content": harbor_task.instruction}], "Use Harbor's parsed instruction."
    assert row["data_source"] == "harbor", "Keep the generic Harbor dataset name."


def test_evaluation_rows_keep_distinct_tasks(harbor_task_root):
    rows = build_rows(harbor_task_root, ["sample"], "reward", data_source="terminal-bench@2.0")
    assert rows[0]["data_source"] == "terminal-bench@2.0", "Keep benchmark metrics separate."
    assert rows[0]["agent_name"] == "harbor_agent", "Use the same Harbor agent for evaluation."
    with pytest.raises(ValueError, match="Duplicate"):
        build_rows(harbor_task_root, ["sample", "./sample"], "reward")


@pytest.mark.parametrize(
    "section,setting",
    [
        ("environment", "gpus = 1"),
        ("environment", 'network_mode = "no-network"'),
        ("agent", 'user = "nobody"'),
        ("verifier", 'environment_mode = "separate"'),
    ],
)
def test_unsupported_capabilities_fail_before_admission(harbor_task_root, section, setting):
    config = harbor_task_root / "sample/task.toml"
    config.write_text(config.read_text().replace(f"[{section}]", f"[{section}]\n{setting}"))
    with pytest.raises(SandboxCapabilityError):
        load_task(harbor_task_root, "sample")


def test_task_paths_stay_under_root(harbor_task_root):
    root = harbor_task_root
    (root / "escape").symlink_to(root.parent, target_is_directory=True)
    for path in ("../other", "escape/other", str(root / "sample")):
        with pytest.raises(ValueError, match="relative"):
            load_task(root, path)


async def test_environment_borrows_handle_and_translates_commands(harbor_task):
    handle = AsyncMock(sandbox_id="one")
    handle.exec.return_value = ExecResult(7, "stdout", "stderr")
    async with bind_environment(harbor_task, handle) as env:
        result = await env.exec("false", cwd="/work", env={"KEY": "val"}, timeout_sec=3, user="root")
        handle.exec.assert_awaited_once_with(
            "bash -c false", cwd="/work", env={"TEST": "agent", "KEY": "val"}, timeout_s=3
        )
        assert (result.return_code, result.stdout, result.stderr) == (7, "stdout", "stderr"), "Keep command failures."
        with pytest.raises(SandboxCapabilityError):
            await env.exec("true", user=42)
        with pytest.raises(SandboxError):
            await env.start()
    with pytest.raises(RuntimeError, match="detached"):
        await env.exec("true")
    handle.terminate.assert_not_awaited()


async def test_file_and_directory_round_trip(harbor_task, tmp_path):
    handle = AsyncMock(sandbox_id="one")
    handle.exec.return_value = ExecResult(0, "")
    async with bind_environment(harbor_task, handle) as env:
        source = tmp_path / "source"
        (source / "nested").mkdir(parents=True)
        sample = source / "nested/test.sh"
        sample.write_bytes(b"test\x00file")
        sample.chmod(0o755)
        await env.upload_file(sample, "/tmp/file")
        handle.write_bytes.assert_awaited_once_with("/tmp/file", sample.read_bytes())
        handle.read_bytes.return_value = sample.read_bytes()
        await env.download_file("/tmp/file", tmp_path / "download/file")
        assert (tmp_path / "download/file").read_bytes() == sample.read_bytes(), "Preserve binary data."
        await env.upload_dir(source, "/tmp/directory with spaces")
        handle.read_bytes.return_value = handle.write_bytes.await_args.args[1]
        await env.download_dir("/tmp/directory with spaces", tmp_path / "result")
        result = tmp_path / "result/nested/test.sh"
        assert result.read_bytes() == sample.read_bytes() and result.stat().st_mode & 0o100, "Preserve verifier modes."
        sample.unlink()
        sample.symlink_to(source)
        with pytest.raises(ValueError, match="link"):
            _pack(source)


@pytest.mark.parametrize(
    "name,kind",
    [
        ("../escape", tarfile.REGTYPE),
        ("/escape", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("device", tarfile.CHRTYPE),
    ],
)
def test_reject_untrusted_verifier_archive(tmp_path, name, kind):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        member = tarfile.TarInfo(name)
        member.type = kind
        member.linkname = "../escape"
        archive.addfile(member)
    with pytest.raises(ValueError, match="Unsafe"):
        _unpack(data.getvalue(), tmp_path / "logs")
    assert not (tmp_path / "escape").exists(), "A task cannot write outside its trial directory."
