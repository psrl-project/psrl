"""Wall-clock episode budget with deferred arming and explicit release."""

from __future__ import annotations

import asyncio
import time
from typing import TypeVar

_T = TypeVar("_T")


class EpisodeBudgetExpired(Exception):
    """Raised by `EpisodeBudget.wait_for` when the episode budget runs out.

    Kept distinct from `TimeoutError` so downstream call timeouts are not
    misclassified as episode budget expiry.
    """


class EpisodeBudget:
    """A wall-clock budget that can start after provisioning and release before grading."""

    def __init__(
        self,
        total_s: float | None,
        *,
        starts_after_provisioning: bool = False,
    ) -> None:
        self.total_s = total_s
        self._starts_after_provisioning = starts_after_provisioning
        self._created_at = time.monotonic()
        self._armed_at: float | None = None
        self._wait_s = 0.0
        self._armed = asyncio.Event()
        self._released = asyncio.Event()

    def arm(self) -> None:
        """Start the episode clock, recording provisioning wait time."""
        if self._armed_at is not None:
            return
        now = time.monotonic()
        self._armed_at = now
        self._wait_s = now - self._created_at
        self._armed.set()

    def release(self) -> None:
        """Stop enforcing the episode budget so post-episode grading runs under its own."""
        self._released.set()

    def wait_s(self) -> float:
        """Return wall-clock seconds spent before the episode started."""
        if self._armed_at is not None:
            return self._wait_s
        return time.monotonic() - self._created_at

    def remaining_s(self) -> float | None:
        """Return budget left in seconds, or None while unarmed/unbounded."""
        if self.total_s is None or self._armed_at is None:
            return None
        return max(0.0, self.total_s - (time.monotonic() - self._armed_at))

    async def wait_for(self, task: asyncio.Task[_T]) -> _T:
        """Await `task` under the budget, raising `EpisodeBudgetExpired` on expiry."""
        if not self._starts_after_provisioning:
            self.arm()
        if self.total_s is None:
            return await task
        while not self._released.is_set():
            remaining = self.remaining_s()
            released = asyncio.create_task(self._released.wait())
            try:
                if remaining is None:
                    armed = asyncio.create_task(self._armed.wait())
                    try:
                        done, _ = await asyncio.wait({task, armed, released}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        armed.cancel()
                else:
                    done, _ = await asyncio.wait(
                        {task, released}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
                    )
            finally:
                released.cancel()
            if task in done:
                return task.result()
            if self._released.is_set():
                break
            if remaining is not None:
                raise EpisodeBudgetExpired(
                    f"Episode budget of {self.total_s}s expired (waited {self.wait_s():.0f}s before start)."
                )
        return await task
