"""Unified versioned framing for NIXL agent-level control and chunk-completion notifications."""

from __future__ import annotations

import logging
import os
import pickle
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

psrl_logger = logging.getLogger(__file__)
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "INFO"))

# 4-byte protocol tag + 1-byte version checked in O(1) before unpickling.
_WIRE_PREFIX = b"PSRL\x01"


class NotifKind(Enum):
    """Message kind carried by a framed PSRL NIXL notification."""

    SHARDING = "sharding"
    CLIENT_INFO = "client_info"
    TEMP_MAPPING = "temp_mapping"
    UPDATE_INFO = "update_info"
    MEMBER_LEAVE = "member_leave"
    LEAVE_ACK = "leave_ack"
    PULL_PREEMPT = "pull_preempt"
    PULL_PREEMPT_ACK = "pull_preempt_ack"
    CHUNK_DONE = "chunk_done"


@dataclass(frozen=True)
class HandshakeNotif:
    """One decoded PSRL NIXL notification."""

    kind: NotifKind
    entries: dict[str, Any]


def encode(kind: NotifKind, entries: dict[str, Any]) -> bytes:
    """Frame and serialise ``entries`` under ``kind``."""
    return _WIRE_PREFIX + pickle.dumps((kind.value, entries), protocol=pickle.HIGHEST_PROTOCOL)


def decode(raw: bytes) -> HandshakeNotif | None:
    """Decode a framed PSRL notification, returning None for foreign or malformed bytes."""
    if not isinstance(raw, (bytes, bytearray)) or not raw.startswith(_WIRE_PREFIX):
        return None
    try:
        kind_value, entries = pickle.loads(bytes(raw[len(_WIRE_PREFIX) :]))
    except Exception:
        psrl_logger.error("PSRL notification carried wire prefix but failed to decode")
        return None
    if not isinstance(entries, dict):
        return None
    try:
        return HandshakeNotif(kind=NotifKind(kind_value), entries=entries)
    except ValueError:
        return None


# --- Leave revocation and connection-only metadata ---


def encode_member_leave(leaver: str, leaver_agent: str) -> bytes:
    """Server -> peer: forget ``leaver`` and evict ``leaver_agent`` descriptors."""
    return encode(NotifKind.MEMBER_LEAVE, {leaver: {"agent": leaver_agent}})


def encode_leave_ack(leaver: str, held: bool) -> bytes:
    """Peer -> server: local descriptor eviction for ``leaver`` has completed."""
    return encode(NotifKind.LEAVE_ACK, {leaver: {"held": bool(held)}})


def revoke_descriptors(agent, remote_agent_name: str) -> None:
    """Evict ``remote_agent_name`` from ``agent`` so stale descriptors fail closed."""
    from nixl._bindings import nixlNotFoundError

    try:
        agent.remove_remote_agent(remote_agent_name)
    except nixlNotFoundError:
        pass


@dataclass(frozen=True)
class RevokeOutcome:
    """Which holders confirmed descriptor eviction and which did not."""

    leaver: str
    required: frozenset[str]
    acked: frozenset[str]

    @property
    def complete(self) -> bool:
        return self.required <= self.acked

    def describe(self) -> str:
        missing = sorted(self.required - self.acked)
        if not missing:
            return f"{self.leaver}: all {len(self.required)} holder(s) confirmed revocation"
        return (
            f"{self.leaver}: {len(missing)} of {len(self.required)} holder(s) did not "
            f"confirm revocation ({missing}), releasing memory is not yet safe"
        )


def conn_info_only(agent, mem_type: str = "VRAM") -> bytes:
    """Return connection-info metadata for ``agent`` with an empty descriptor list."""
    import nixl._bindings as nixlBind

    empty = nixlBind.nixlRegDList(getattr(nixlBind, f"{mem_type}_SEG"), [])
    return agent.get_partial_agent_metadata(empty, True)


# --- Peer-diffusion chunk completion signals ---


class ChunkCompletionPublisher:
    """Designate side: notify followers once a chunk's local transfer completes."""

    def __init__(self, sender_name: str, send: Callable[[str, bytes], None]) -> None:
        self._sender_name = sender_name
        self._send = send

    def publish(self, version: int, chunk: int, followers: Sequence[str]) -> int:
        """Notify each follower that ``chunk`` of ``version`` is readable."""
        if not followers:
            return 0
        payload = encode(NotifKind.CHUNK_DONE, {"version": version, "chunk": chunk, "sender": self._sender_name})
        sent = 0
        for follower in followers:
            if follower != self._sender_name:
                self._send(follower, payload)
                sent += 1
        return sent


class ChunkCompletionWaiter:
    """Follower side: wait until named designates report ``(version, chunk)``."""

    def __init__(
        self,
        drain: Callable[[], dict[str, list[bytes]]],
        stash_foreign: Callable[[str, bytes], None],
        poll_interval: float = 0.0005,
    ) -> None:
        self._drain = drain
        self._stash_foreign = stash_foreign
        self._poll_interval = poll_interval
        self._seen: set[tuple[int, int, str]] = set()

    def absorb(self) -> int:
        """Drain once, absorbing chunk signals and forwarding non-chunk payloads to ``stash_foreign``."""
        gained = 0
        for agent_name, payloads in self._drain().items():
            for payload in payloads:
                notif = decode(payload)
                if notif is None or notif.kind is not NotifKind.CHUNK_DONE:
                    self._stash_foreign(agent_name, payload)
                    continue
                entries = notif.entries
                key = (int(entries["version"]), int(entries["chunk"]), str(entries["sender"]))
                if key not in self._seen:
                    self._seen.add(key)
                    gained += 1
        return gained

    def wait_for(
        self,
        version: int,
        chunk: int,
        sources: Iterable[str],
        timeout: float = 600.0,
    ) -> None:
        """Block until every designate in ``sources`` has reported ``(version, chunk)``."""
        pending = {s for s in sources if (version, chunk, s) not in self._seen}
        if not pending:
            return
        start = time.monotonic()
        while pending:
            self.absorb()
            pending = {s for s in pending if (version, chunk, s) not in self._seen}
            if not pending:
                return
            if time.monotonic() - start > timeout:
                raise TimeoutError(
                    f"timed out after {timeout}s waiting for chunk {chunk} of version "
                    f"{version} from {sorted(pending)}, received "
                    f"{sorted(s for s in self._seen if s[0] == version and s[1] == chunk)}"
                )
            time.sleep(self._poll_interval)
