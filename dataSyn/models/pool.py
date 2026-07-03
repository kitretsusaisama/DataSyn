"""LRU model warm pool.

Holds up to ``ModelsConfig.pool_size`` loaded models keyed by
``(model_id, quantize)``. ``acquire`` returns a loaded model, blocking up to
``timeout`` seconds; ``release`` puts it back. LRU eviction when over
capacity.

The pool is per-process; multiple workers each have their own pool. The
orchestrator serializes work per model through the pool so VRAM doesn't
get blown by accidentally loading the same model twice.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.models.loader import load_model


class ModelPool:
    def __init__(self, *, max_size: int = 1, default_timeout: float = 30.0) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._max_size = max_size
        self._default_timeout = default_timeout
        self._cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._waiters: dict[tuple[str, str], threading.Semaphore] = {}

    def acquire(
        self,
        model_id: str,
        quantize: str = "none",
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Return a loaded model. Blocks if a load is already in flight."""
        key = (model_id, quantize)
        deadline = time.monotonic() + (timeout if timeout is not None else self._default_timeout)
        with self._lock:
            sem = self._waiters.get(key)
            if sem is None:
                sem = threading.Semaphore(1)
                self._waiters[key] = sem
        if not sem.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise FatalError(f"timed out waiting for model {model_id} ({quantize})")
        try:
            with self._lock:
                if key in self._cache:
                    entry = self._cache.pop(key)
                    self._cache[key] = entry
                    return entry
            return self._load(key, deadline)
        finally:
            sem.release()

    def _load(self, key: tuple[str, str], deadline: float) -> dict[str, Any]:
        while True:
            try:
                with self._lock:
                    if self._cache_full_for_new():
                        oldest_key, oldest = self._cache.popitem(last=False)
                        del oldest
                loaded = load_model(key[0], quantize=key[1])
                with self._lock:
                    self._cache[key] = loaded
                return loaded
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.5)

    def _cache_full_for_new(self) -> bool:
        return len(self._cache) >= self._max_size

    def release(self, model_id: str, quantize: str = "none") -> None:
        key = (model_id, quantize)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)

    def shutdown(self) -> None:
        with self._lock:
            self._cache.clear()


_GLOBAL = ModelPool()


def get_global() -> ModelPool:
    return _GLOBAL


__all__ = ["ModelPool", "get_global"]
