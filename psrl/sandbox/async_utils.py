"""Cancellation boundaries and lock helpers for resource ownership transitions."""

import asyncio
import concurrent.futures
from collections.abc import Awaitable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


async def acquire_nowait(lock: asyncio.Lock) -> bool:
    """Take a lock without waiting, reporting whether it was free.

    Used where waiting would defeat the point: an idle pass that blocked on a
    sandbox's exec lock would hold the pass open for the whole of a long command,
    when the right answer is to skip that sandbox and decide again next time.
    """
    if lock.locked():
        return False
    await lock.acquire()
    return True


async def complete_cleanup(operation: Awaitable[T]) -> T:
    """
    Finish an ownership transition before propagating any caller cancellation.

    Repeated cancellation must not interrupt the underlying operation. Callers
    retain ownership and retry if the operation itself fails.
    """
    task = asyncio.ensure_future(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


def run_coroutine_on_loop(
    event_loop: asyncio.AbstractEventLoop,
    coroutine: Coroutine[Any, Any, T],
    *,
    timeout_s: float | None = None,
) -> T:
    """Submit a coroutine to an event loop and wait synchronously for its result."""
    future = asyncio.run_coroutine_threadsafe(coroutine, event_loop)
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError:
        future.cancel()
        raise TimeoutError("Operation timed out while waiting for its owner event loop.") from None
