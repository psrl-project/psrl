"""Wall-clock episode budget helper distinguishing episode expiry from downstream timeouts."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

_T = TypeVar("_T")


class EpisodeBudgetExpired(Exception):
    """
    Raised when an episode exceeds its configured wall-clock budget.

    Kept distinct from `TimeoutError` so downstream call timeouts are not
    misclassified as episode budget expiry.
    """


async def run_with_episode_budget(
    coro: Coroutine[Any, Any, _T],
    timeout_s: float | None,
) -> _T:
    """Await `coro` under an optional wall-clock budget, cancelling it on expiry or external cancellation."""
    if timeout_s is None:
        return await coro
    task = asyncio.create_task(coro)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout_s)
        if task not in done:
            raise EpisodeBudgetExpired(f"Episode budget of {timeout_s}s expired.")
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
