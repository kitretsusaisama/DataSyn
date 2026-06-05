"""Unit tests for dataSyn.cas (optimistic concurrency)."""

from __future__ import annotations

import json
import threading

import pytest

from dataSyn.cas import CASConflictError, VersionedStore
from dataSyn.errors import SchemaError
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_set_initial_creates_v1() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    vv = store.set_initial({"a": 1})
    assert vv.version == 1
    assert vv.value == {"a": 1}


def test_set_initial_raises_on_existing() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    store.set_initial({"a": 1})
    with pytest.raises(CASConflictError):
        store.set_initial({"a": 2})


def test_cas_advances_version() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    store.set_initial({"a": 1})
    v2 = store.compare_and_set(1, {"a": 2})
    assert v2.version == 2
    assert v2.value == {"a": 2}


def test_cas_detects_stale_version() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    store.set_initial({"a": 1})
    store.compare_and_set(1, {"a": 2})
    with pytest.raises(CASConflictError) as exc:
        store.compare_and_set(1, {"a": 99})  # stale
    assert exc.value.expected == 1
    assert exc.value.actual == 2


def test_cas_with_zero_on_empty_creates_v1() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    vv = store.compare_and_set(0, {"a": 1})
    assert vv.version == 1


def test_cas_with_zero_on_present_raises() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    store.set_initial({"a": 1})
    with pytest.raises(CASConflictError):
        store.compare_and_set(0, {"a": 2})


def test_cas_on_corrupt_value_raises_schema_error() -> None:
    s = FakeStorage()
    s.put("k", b"not-json")
    store = VersionedStore(s, "k")
    with pytest.raises(SchemaError):
        store.get()


def test_cas_concurrent_writers_only_one_wins_per_generation() -> None:
    s = FakeStorage()
    store = VersionedStore(s, "k")
    v0 = store.set_initial({"a": 0})
    winners: list[int] = []
    barrier = threading.Barrier(8)

    def writer() -> None:
        barrier.wait()
        try:
            store.compare_and_set(v0.version, {"a": 1})
            winners.append(1)
        except CASConflictError:
            winners.append(0)

    threads = [threading.Thread(target=writer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(winners) == 1, f"exactly one writer should win, got {winners}"


def test_cas_persistence_format() -> None:
    """The on-storage format is {"value": ..., "version": N} — verified by direct read."""
    s = FakeStorage()
    store = VersionedStore(s, "k")
    store.set_initial({"a": 1})
    raw = s.get("k")
    assert raw is not None
    doc = json.loads(raw)
    assert doc["version"] == 1
    assert doc["value"] == {"a": 1}
