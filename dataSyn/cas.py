"""Optimistic concurrency control (CAS) on a Storage backend.

A CAS operation: `compare_and_set(key, expected_version, new_value) -> VersionedValue`.
The first writer of a new key gets version 1; subsequent CASes must pass the
current version. This is the single-writer primitive that powers the manifest FSM
and the control plane, and it is what makes two workers unable to both claim
the same batch.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from dataSyn.errors import SchemaError
from dataSyn.storage.base import Storage


@dataclass(frozen=True)
class VersionedValue:
    value: dict[str, Any]
    version: int


class CASConflictError(Exception):
    """Raised when a CAS sees a stale version."""

    def __init__(self, key: str, expected: int, actual: int) -> None:
        super().__init__(f"CAS conflict on {key}: expected version {expected}, got {actual}")
        self.key = key
        self.expected = expected
        self.actual = actual


class VersionedStore:
    """Wraps a Storage with versioned CAS semantics.

    The value stored under `key` is a JSON document `{"value": ..., "version": N}`.
    """

    def __init__(self, storage: Storage, key: str) -> None:
        self._storage = storage
        self._key = key
        self._lock = threading.Lock()

    @property
    def key(self) -> str:
        return self._key

    def get(self) -> VersionedValue | None:
        raw = self._storage.get(self._key)
        if raw is None:
            return None
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise SchemaError(f"Corrupt CAS value at {self._key}: {e}") from e
        return VersionedValue(value=doc["value"], version=int(doc["version"]))

    def set_initial(self, value: dict[str, Any]) -> VersionedValue:
        """Set the value if the key does not exist. Returns the new VersionedValue."""
        with self._lock:
            existing = self._storage.get(self._key)
            if existing is not None:
                raise CASConflictError(self._key, expected=0, actual=1)
            doc = {"value": value, "version": 1}
            self._storage.put(self._key, json.dumps(doc).encode("utf-8"))
            return VersionedValue(value=value, version=1)

    def compare_and_set(
        self, expected_version: int, new_value: dict[str, Any]
    ) -> VersionedValue:
        """Atomically replace if current version == expected_version.

        - expected_version=0, key absent → set to version 1.
        - expected_version=0, key present → conflict.
        - expected_version != actual → conflict.
        - match → set to expected_version+1.
        """
        with self._lock:
            existing_raw = self._storage.get(self._key)
            if existing_raw is None:
                if expected_version == 0:
                    doc = {"value": new_value, "version": 1}
                    self._storage.put(self._key, json.dumps(doc).encode("utf-8"))
                    return VersionedValue(value=new_value, version=1)
                raise CASConflictError(self._key, expected=expected_version, actual=0)
            try:
                existing_doc = json.loads(existing_raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise SchemaError(f"Corrupt CAS value at {self._key}: {e}") from e
            actual_version = int(existing_doc["version"])
            if actual_version != expected_version:
                raise CASConflictError(
                    self._key,
                    expected=expected_version,
                    actual=actual_version,
                )
            new_doc = {"value": new_value, "version": expected_version + 1}
            self._storage.put(self._key, json.dumps(new_doc).encode("utf-8"))
            return VersionedValue(value=new_value, version=expected_version + 1)
