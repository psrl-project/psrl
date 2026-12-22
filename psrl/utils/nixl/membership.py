"""Elastic NIXL cluster membership: LCM join admission, drain, and confirmed revocation."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from psrl.utils.nixl.nixl_spec import lcm


class JoinVerdict(Enum):
    """Three-way outcome of checking a joining client's shard mesh against the cluster LCM."""

    FAST_PATH = "fast_path"
    RESHARD = "reshard"
    REJECT = "reject"


@dataclass(frozen=True)
class JoinDecision:
    """Join admission verdict and one-line diagnostic detail."""

    verdict: JoinVerdict
    detail: str


def classify_join(
    current_finest: Mapping[int, int],
    new_mesh: Mapping[int, int],
    tensor_shapes: Mapping[str, tuple[int, ...]],
) -> JoinDecision:
    """Decide whether a client with ``new_mesh`` takes FAST_PATH, RESHARD, or REJECT."""
    current = dict(current_finest)
    merged = dict(current)
    for dim, count in new_mesh.items():
        merged[dim] = lcm(merged.get(dim, 1), count)
    if merged == current or not current:
        return JoinDecision(JoinVerdict.FAST_PATH, f"finest mesh unchanged at {current}")

    blocking: list[tuple[str, int, int, int]] = []
    for key, shape in tensor_shapes.items():
        for dim, new_count in merged.items():
            if dim >= len(shape):
                continue
            old_count = current.get(dim, 1)
            if new_count == old_count:
                continue
            dim_size = shape[dim]
            if (
                old_count == 0
                or dim_size % old_count != 0
                or new_count % old_count != 0
                or (dim_size // old_count) % (new_count // old_count) != 0
            ):
                blocking.append((key, dim, dim_size, new_count))

    requested = max(new_mesh.values()) if new_mesh else 1
    ceiling = max(current.values())
    suggestions = sorted(
        (d for d in range(1, ceiling + 1) if ceiling % d == 0),
        key=lambda d: (abs(d - requested), -d),
    )[:4]
    if blocking:
        offenders = ", ".join(f"{k}.dim{d}({s}) % {c} != 0" for k, d, s, c in blocking[:3])
        more = "" if len(blocking) <= 3 else f" (+{len(blocking) - 3} more)"
        return JoinDecision(
            JoinVerdict.REJECT,
            f"finest mesh {current} -> {merged} cannot shard {offenders}{more}, use a divisor in {suggestions}",
        )
    ratio = math.prod(merged.values()) // math.prod(current.values())
    return JoinDecision(
        JoinVerdict.RESHARD,
        f"finest mesh rises {current} -> {merged} (x{ratio}), use a divisor in {suggestions} to avoid resharding",
    )


class MembershipEvent(Enum):
    JOINED = "joined"
    LEFT = "left"
    REFUSED = "refused"


@dataclass(frozen=True)
class MembershipChange:
    event: MembershipEvent
    client: str
    reason: str = ""


@dataclass
class Membership:
    """Track active members, draining leavers, and confirmed descriptor revocations."""

    admit: Callable[[str], tuple[bool, bool, str]]
    members: set[str] = field(default_factory=set)
    _draining: set[str] = field(default_factory=set)
    _revocations: dict[str, set[str]] = field(default_factory=dict)

    def join(self, client: str) -> MembershipChange:
        """Admit ``client`` if ``admit`` permits it."""
        allowed, _needs_reshard, reason = self.admit(client)
        if not allowed:
            return MembershipChange(MembershipEvent.REFUSED, client, reason)
        self.members.add(client)
        self._draining.discard(client)
        return MembershipChange(MembershipEvent.JOINED, client, reason)

    def begin_leave(self, client: str) -> None:
        """Stop routing reads to ``client`` while letting in-flight reads drain."""
        if client not in self.members:
            raise KeyError(f"{client} is not a member, nothing to drain")
        self._draining.add(client)
        self._revocations.pop(client, None)

    def record_revocation(self, client: str, holder: str) -> None:
        """Record that ``holder`` has evicted ``client``'s descriptors."""
        self._revocations.setdefault(client, set()).add(holder)

    def revoked_by(self, client: str) -> set[str]:
        """Return holders that confirmed eviction of ``client``."""
        return set(self._revocations.get(client, set()))

    def complete_leave(
        self,
        client: str,
        in_flight: int,
        required_revokers: set[str] | None = None,
    ) -> MembershipChange:
        """Remove ``client`` once readers have drained and required holders confirmed revocation."""
        if client not in self._draining:
            raise KeyError(f"{client} was removed without begin_leave, readers may still be mid-transfer")
        if in_flight > 0:
            raise RuntimeError(f"{client} still has {in_flight} reader(s) in flight, cannot release memory")
        required = self.members - {client} if required_revokers is None else set(required_revokers)
        missing = required - self.revoked_by(client)
        if missing:
            raise RuntimeError(f"{client} has not been revoked by {sorted(missing)}, cannot release memory")

        self.members.discard(client)
        self._draining.discard(client)
        self._revocations.pop(client, None)
        return MembershipChange(MembershipEvent.LEFT, client, "drained")
