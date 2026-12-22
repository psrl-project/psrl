from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from psrl.sandbox.types import ExecResult, SandboxCommandTimeout
from psrl.utils.common.http_utils import SESSION_TURN_BUDGET_ERROR_CODE
from psrl.workers.agent_loop.harness import (
    CLAUDE_CODE_STREAM_JSON,
    CODEX_JSONL,
    STOP_REASON_MAX_TURNS,
    ClaudeCodeConfig,
    CodexConfig,
    CommandHarness,
    HarnessRuntime,
    create_harness,
    episode_summary,
    parse_harness_config,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.asyncio
async def test_typed_harness_configs_prepare_and_timeout_semantics():
    files: dict[str, bytes] = {}

    async def _exec(cmd, **kw):
        return ExecResult(exit_code=0, stdout="")

    async def _write(path, data):
        files[path] = data

    sandbox = SimpleNamespace(exec=_exec, write_bytes=_write)
    runtime = HarnessRuntime(
        session_id="sid-1",
        session_root_url="http://10.0.0.5:8200/sessions/sid-1",
        workdir="/testbed",
        model="qwen3",
        context_window_tokens=65536,
        compaction_token_limit=49152,
        max_turns=20,
    )

    cc_cfg = parse_harness_config({"kind": "claude_code", "executable": "claude", "thinking_enabled": False})
    assert isinstance(cc_cfg, ClaudeCodeConfig)
    cc_cmd = create_harness(cc_cfg, sandbox).build_command("fix", runtime)
    assert "--include-partial-messages" not in cc_cmd and "--max-turns" in cc_cmd

    cx_cfg = parse_harness_config({"kind": "codex", "executable": "codex", "reasoning_effort": "high"})
    assert isinstance(cx_cfg, CodexConfig) and CommandHarness.needs_runtime_mount is False
    codex = create_harness(cx_cfg, sandbox)
    await codex.prepare(runtime)
    assert "model_auto_compact_token_limit = 49152" in files["/root/.codex/config.toml"].decode()
    assert json.loads(files["/root/.codex/model_catalog.json"])["models"][0]["apply_patch_tool_type"] == "freeform"

    # Without deadline_s (discard mode), infrastructure SandboxCommandTimeout must propagate.
    async def _timeout_exec(cmd, **kw):
        raise SandboxCommandTimeout("infra timeout")

    with pytest.raises(SandboxCommandTimeout):
        await create_harness(cx_cfg, SimpleNamespace(exec=_timeout_exec)).run("p", runtime, deadline_s=None)

    cc_log = b"\n".join(
        [
            json.dumps({"type": "result", "num_turns": 4, "terminal_reason": "completed"}).encode(),
            json.dumps({"type": "result", "num_turns": 6, "subtype": "error_max_turns"}).encode(),
        ]
    )
    cc = episode_summary(CLAUDE_CODE_STREAM_JSON, cc_log)
    assert cc is not None and cc.stop_reason == STOP_REASON_MAX_TURNS and cc.num_turns == 9

    cx_log = json.dumps({"type": "error", "message": f"400 {SESSION_TURN_BUDGET_ERROR_CODE}"}).encode()
    cx = episode_summary(CODEX_JSONL, cx_log)
    assert cx is not None and cx.stop_reason == STOP_REASON_MAX_TURNS
