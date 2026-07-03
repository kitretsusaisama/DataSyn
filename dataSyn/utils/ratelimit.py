"""Per-model token-bucket rate limiter.

The release gate blocks the run if any model's cumulative cost exceeds
``CostLedger.budget_usd``; the rate limiter prevents an individual call
from saturating an upstream provider.

The bucket has a configurable ``tokens_per_s`` and ``burst``. ``consume``
returns ``True`` if the request can proceed, ``False`` if it must wait or
back off. ``acquire`` blocks (with a timeout) until the bucket has room.

This is in-process; for multi-worker fairness the supervisor reads
``CostLedger`` from storage on every batch.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenBucket:
    tokens_per_s: float
    burst: int
    tokens: float = field(init=False)
    last_refill: float = field(init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.tokens_per_s <= 0:
            raise ValueError("tokens_per_s must be positive")
        if self.burst <= 0:
            raise ValueError("burst must be positive")
        self.tokens = float(self.burst)
        self.last_refill = time.monotonic()

    def _refill_locked(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_refill
        if elapsed > 0:
            self.tokens = min(self.burst, self.tokens + elapsed * self.tokens_per_s)
            self.last_refill = now

    def consume(self, n: int = 1) -> bool:
        if n <= 0:
            return True
        if n > self.burst:
            return False
        with self._lock:
            self._refill_locked()
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False

    def acquire(self, n: int = 1, *, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.consume(n):
                return True
            if time.monotonic() >= deadline:
                return False
            needed = n - self.tokens
            wait = max(0.001, needed / max(self.tokens_per_s, 1e-9))
            time.sleep(min(wait, deadline - time.monotonic()))


class RateLimiter:
    """A registry of per-``model_id`` token buckets."""

    def __init__(self) -> None:
        self._buckets: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def configure(self, model_id: str, *, tokens_per_s: float, burst: int) -> None:
        with self._lock:
            self._buckets[model_id] = TokenBucket(tokens_per_s=tokens_per_s, burst=burst)

    def consume(self, model_id: str, n: int = 1) -> bool:
        with self._lock:
            bucket = self._buckets.get(model_id)
        if bucket is None:
            return True
        return bucket.consume(n)

    def acquire(self, model_id: str, n: int = 1, *, timeout: float = 30.0) -> bool:
        with self._lock:
            bucket = self._buckets.get(model_id)
        if bucket is None:
            return True
        return bucket.acquire(n, timeout=timeout)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                mid: {"tokens_per_s": b.tokens_per_s, "burst": b.burst, "tokens": b.tokens}
                for mid, b in self._buckets.items()
            }


_GLOBAL = RateLimiter()


def get_global() -> RateLimiter:
    return _GLOBAL


__all__ = ["RateLimiter", "TokenBucket", "get_global"]
