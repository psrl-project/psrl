"""Parse machine-readable episode reports emitted by harness CLIs.

The CLI's own structured output is the authority for episode turn counts and
max-turn stops across context rewrites (e.g. Claude Code auto-compact) and
router-enforced turn budgets (Codex).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from psrl.utils.common.http_utils import SESSION_TURN_BUDGET_ERROR_CODE

CLAUDE_CODE_STREAM_JSON = "claude_code_stream_json"
CODEX_JSONL = "codex_jsonl"
STOP_REASON_MAX_TURNS = "max_turns"


@dataclass(frozen=True)
class HarnessEpisodeSummary:
    """Episode verdict reported by the harness CLI."""

    stop_reason: str | None = None
    num_turns: int | None = None
    background_subagents: int | None = None


def episode_summary(trajectory_format: str, log_bytes: bytes) -> HarnessEpisodeSummary | None:
    """Parse a harness log for what the CLI reported about the episode, or None."""
    parser = _EPISODE_PARSERS.get(trajectory_format)
    return parser(log_bytes) if parser is not None else None


def _iter_json_events(log_bytes: bytes) -> Iterator[dict]:
    """Yield JSON object lines from a JSONL stream, skipping non-JSON or truncated lines."""
    for raw_line in log_bytes.splitlines():
        line = raw_line.strip()
        if not line.startswith(b"{"):
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(event, dict):
            yield event


def _parse_claude_code_episode(log_bytes: bytes) -> HarnessEpisodeSummary | None:
    """Read Claude Code `stream-json` result events and sum internal continuation runs."""
    capped = False
    saw_turns = False
    turns = 0
    last_reason: str | None = None
    found = False
    background_subagents: int | None = None

    for event in _iter_json_events(log_bytes):
        if event.get("type") != "result":
            continue
        found = True
        reported = event.get("num_turns")
        run_turns = reported if isinstance(reported, int) and reported >= 0 else None
        stats = event.get("subagent_stats")
        if isinstance(stats, dict) and isinstance(stats.get("started_in_background"), int):
            killed = stats.get("killed")
            killed_total = (
                sum(int(v) for v in killed.values() if isinstance(v, int)) if isinstance(killed, dict) else 0
            )
            completed = int(stats["completed"]) if isinstance(stats.get("completed"), int) else 0
            failed = int(stats["failed"]) if isinstance(stats.get("failed"), int) else 0
            background_subagents = max(0, int(stats["started_in_background"]) - completed - failed - killed_total)
        hit_cap = event.get("terminal_reason") == STOP_REASON_MAX_TURNS or event.get("subtype") == "error_max_turns"
        if hit_cap:
            capped = True
            # A capped run reports the turn it refused to start, one above completed turns.
            if run_turns is not None:
                run_turns = max(0, run_turns - 1)
        else:
            last_reason = event.get("terminal_reason") or event.get("subtype") or last_reason
        if run_turns is not None:
            saw_turns = True
            turns += run_turns

    if not found:
        return None
    return HarnessEpisodeSummary(
        stop_reason=STOP_REASON_MAX_TURNS if capped else last_reason,
        num_turns=turns if saw_turns else None,
        background_subagents=background_subagents,
    )


def _parse_codex_episode(log_bytes: bytes) -> HarnessEpisodeSummary | None:
    """Detect router-enforced turn budget exhaustion and live subagent counts in Codex JSONL."""
    stop_reason = None
    agents: dict[str, str] = {}
    for event in _iter_json_events(log_bytes):
        msg = None
        if event.get("type") == "error" and isinstance(event.get("message"), str):
            msg = event["message"]
        elif event.get("type") == "turn.failed" and isinstance(event.get("error"), dict):
            raw = event["error"].get("message")
            if isinstance(raw, str):
                msg = raw
        if msg and SESSION_TURN_BUDGET_ERROR_CODE in msg:
            stop_reason = STOP_REASON_MAX_TURNS
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") == "collab_tool_call":
            states = item.get("agents_states")
            if isinstance(states, dict):
                for agent_id, st in states.items():
                    if isinstance(st, dict) and isinstance(st.get("status"), str):
                        agents[str(agent_id)] = st["status"]
    if stop_reason is None and not agents:
        return None
    terminal = {"completed", "failed", "killed", "cancelled", "error", "aborted"}
    bg = sum(1 for status in agents.values() if status not in terminal) if agents else None
    return HarnessEpisodeSummary(stop_reason=stop_reason, background_subagents=bg)


_EPISODE_PARSERS: dict[str, Callable[[bytes], HarnessEpisodeSummary | None]] = {
    CLAUDE_CODE_STREAM_JSON: _parse_claude_code_episode,
    CODEX_JSONL: _parse_codex_episode,
}
