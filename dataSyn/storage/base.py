"""Storage protocol. The system of record for all dataSyn I/O."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable


@runtime_checkable
class Storage(Protocol):
    """Interface every storage backend must implement.

    All operations are atomic. Keys are `/`-separated paths.
    `put_if_absent` is the foundation of content-addressable writes (G1).
    """

    def get(self, key: str) -> bytes | None:
        """Return the bytes at `key`, or None if absent."""
        ...

    def put(self, key: str, data: bytes) -> None:
        """Overwrite the bytes at `key`."""
        ...

    def put_if_absent(self, key: str, data: bytes) -> bool:
        """Write only if the key does not already exist. Returns True if written."""
        ...

    def exists(self, key: str) -> bool:
        ...

    def delete(self, key: str) -> bool:
        """Returns True if a key was deleted."""
        ...

    def list(self, prefix: str) -> Iterable[str]:
        """Yield all keys under `prefix`."""
        ...

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:
        """Acquire a lock for `owner`. Returns True if acquired, False if held by another."""
        ...

    def release_lock(self, key: str, owner: str) -> bool:
        """Release a lock held by `owner`. Returns True if released."""
        ...
