"""Bounded async pools (bulkheads). One slow downstream cannot starve others."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")


class Bulkhead:
    """Async bulkhead backed by a Semaphore."""

    def __init__(self, name: str, max_concurrency: int) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.name = name
        self._sem = asyncio.Semaphore(max_concurrency)
        self._max = max_concurrency

    @property
    def capacity(self) -> int:
        return self._max

    async def run(self, fn: Callable[[], Awaitable[T]]) -> T:
        async with self._sem:
            return await fn()


class SyncBulkhead:
    """Sync bulkhead backed by a ThreadPoolExecutor."""

    def __init__(self, name: str, max_concurrency: int) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.name = name
        self._pool = ThreadPoolExecutor(
            max_workers=max_concurrency, thread_name_prefix=f"bulkhead-{name}"
        )

    @property
    def capacity(self) -> int:
        return self._pool._max_workers  # noqa: SLF001

    def submit(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> Future[T]:
        return self._pool.submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
