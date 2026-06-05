"""In-memory storage backend. Used for tests, smoke runs, and Phase 0+ dev."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from typing import Any


class FakeStorage:
    """Thread-safe in-memory storage with the full Storage protocol."""

    def __init__(self) -> None:
        self._data: dict[str, bytes] = {}
        self._locks: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, data: bytes) -> None:
        with self._lock:
            self._data[key] = data

    def put_if_absent(self, key: str, data: bytes) -> bool:
        with self._lock:
            if key in self._data:
                return False
            self._data[key] = data
            return True

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def list(self, prefix: str) -> Iterable[str]:
        with self._lock:
            return [k for k in sorted(self._data) if k.startswith(prefix)]

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        with self._lock:
            now = time.monotonic()
            existing = self._locks.get(key)
            if existing is not None:
                if existing["owner"] == owner:
                    existing["expires_at"] = now + ttl_s
                    return True
                if existing["expires_at"] >= now:
                    return False
            self._locks[key] = {"owner": owner, "expires_at": now + ttl_s}
            return True

    def release_lock(self, key: str, owner: str) -> bool:
        with self._lock:
            existing = self._locks.get(key)
            if existing is None or existing["owner"] != owner:
                return False
            del self._locks[key]
            return True

    def lock_held_by(self, key: str) -> str | None:
        with self._lock:
            entry = self._locks.get(key)
            if entry is None:
                return None
            if entry["expires_at"] < time.monotonic():
                return None
            owner: str | None = entry["owner"]
            return owner

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: str) -> bool:
        return self.exists(key)
