"""Optimistic commit validation for one-sided NIXL weight reads against in-place optimizer writes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PullToken:
    """Per-pull epoch and preemption-ack state tracked until commit."""

    version: int
    start_epoch: int
    ack_epoch: int | None = None


@dataclass(frozen=True)
class Admission:
    admitted: bool
    token: PullToken | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Commit:
    accepted: bool
    version: int | None = None
    reason: str | None = None


@dataclass(frozen=True)
class WriteBatch:
    epoch: int
    version: int
    readers: tuple[tuple[int, int], ...]
    holders: tuple[tuple[int, int], ...]


class WriteState:
    """Epoch/preemption state machine serialised by `PSManager`."""

    def __init__(self, version: int = 0) -> None:
        self.version = int(version)
        self.epoch = 0
        self.state = "open"
        self._inflight: dict[tuple[int, int], PullToken] = {}
        self._instance_version: dict[tuple[int, int], int] = {}
        self._acked: dict[int, set[tuple[int, int]]] = {}
        self._pinned: set[tuple[int, int]] = set()

    def begin_pull(self, instance: tuple[int, int], version: int) -> Admission:
        """Admit a pull when the gate is open and ``instance`` is not pinned as a repair holder."""
        if self.state != "open":
            return Admission(False, reason=f"write_{self.state}")
        if instance in self._pinned:
            return Admission(False, reason="pinned")
        token = PullToken(version=int(version), start_epoch=self.epoch)
        self._inflight[instance] = token
        return Admission(True, token=token)

    def ack(self, instance: tuple[int, int], epoch: int) -> bool:
        """Record a preemption acknowledgement for ``epoch``, returning False if stale."""
        token = self._inflight.get(instance)
        if token is None or epoch != self.epoch or token.start_epoch > epoch:
            return False
        if token.ack_epoch is not None and token.ack_epoch != epoch:
            return False
        token.ack_epoch = epoch
        self._acked.setdefault(epoch, set()).add(instance)
        return True

    def finish_pull(
        self,
        instance: tuple[int, int],
        repaired: bool = False,
        pull_epoch: int | None = None,
        landed_version: int | None = None,
    ) -> Commit:
        """Commit ``instance`` if epoch stayed fixed, or if preempted, acked, and repaired."""
        token = self._inflight.pop(instance, None)
        if token is None:
            return Commit(False, reason="not_inflight")
        effective_epoch = token.start_epoch if pull_epoch is None else int(pull_epoch)
        unchanged = effective_epoch == self.epoch
        repaired_ok = repaired and token.ack_epoch == self.epoch and effective_epoch < self.epoch
        if not (unchanged or repaired_ok):
            return Commit(False, reason="epoch_moved")
        version = (token.version if landed_version is None else int(landed_version)) if repaired_ok else self.version
        self._instance_version[instance] = version
        return Commit(True, version=version)

    def abort_pull(self, instance: tuple[int, int]) -> None:
        self._inflight.pop(instance, None)

    def begin_write(self) -> WriteBatch:
        """Bump epoch before writing parameters and return readers to preempt and repair holders."""
        if self.state not in ("open", "writing"):
            raise RuntimeError(f"begin_write called while {self.state!r}, a write is already closing.")
        self.epoch += 1
        self.state = "closing"
        readers = tuple(sorted(self._inflight))
        holders = tuple(sorted(self.holders(self.version))) if readers else ()
        self._pinned = set(holders)
        return WriteBatch(self.epoch, self.version, readers, holders)

    def start_writing(self) -> None:
        self.state = "writing"

    def publish(self, version: int) -> None:
        """Publish ``version``, reopen pulls, and drop obsolete epoch acks."""
        self.version = int(version)
        self.state = "open"
        self._pinned.clear()
        self._acked = {epoch: who for epoch, who in self._acked.items() if epoch >= self.epoch}

    def abort_write(self) -> None:
        """Keep pulls closed after a failed write until the next `begin_write` bumps epoch."""
        self.state = "writing"

    def holders(self, version: int) -> frozenset[tuple[int, int]]:
        return frozenset(inst for inst, ver in self._instance_version.items() if ver == version)

    def inflight(self) -> frozenset[tuple[int, int]]:
        return frozenset(self._inflight)

    def acked(self, epoch: int) -> frozenset[tuple[int, int]]:
        return frozenset(self._acked.get(epoch, ()))

    def record_published(self, instance: tuple[int, int], version: int) -> None:
        self._instance_version[instance] = int(version)
