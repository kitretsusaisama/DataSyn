"""Unit tests for dataSyn.orchestration.registry (live worker inventory)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dataSyn.orchestration.registry import WorkerRegistry
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_register_round_trip() -> None:
    s = FakeStorage()
    r = WorkerRegistry(s)
    snap = r.register("w1")
    assert snap.worker_id == "w1"
    assert snap.status == "active"
    again = r.get("w1")
    assert again is not None
    assert again.worker_id == "w1"
    assert r.list_active()[0].worker_id == "w1"


def test_heartbeat_updates_fields() -> None:
    s = FakeStorage()
    r = WorkerRegistry(s, lease_s=60)
    r.register("w1")
    snap = r.heartbeat(
        "w1",
        current_batch="batch_a",
        records_done=10,
        records_emitted=12,
    )
    assert snap is not None
    assert snap.current_batch == "batch_a"
    assert snap.records_done == 10
    assert snap.records_emitted == 12


def test_heartbeat_unknown_worker_returns_none() -> None:
    s = FakeStorage()
    r = WorkerRegistry(s)
    assert r.heartbeat("ghost") is None


def test_unregister_is_idempotent() -> None:
    s = FakeStorage()
    r = WorkerRegistry(s)
    r.register("w1")
    assert r.unregister("w1") is True
    assert r.unregister("w1") is False
    assert r.list_active() == []


def test_list_active_marks_stale() -> None:
    s = FakeStorage()
    r = WorkerRegistry(s, lease_s=60, stale_after_s=10)
    r.register("w1")
    # 5 minutes in the future, well past the 10s stale window.
    far_future = datetime.now(UTC) + timedelta(minutes=5)
    snaps = r.list_active(now=far_future)
    assert len(snaps) == 1
    assert snaps[0].status == "stale"


def test_register_overwrites_existing_doc() -> None:
    """Re-registering the same id succeeds (CAS conflict-free at the registry)."""
    import threading

    s = FakeStorage()
    r = WorkerRegistry(s)
    r.register("w1")
    barrier = threading.Barrier(2)

    def re_register() -> None:
        barrier.wait()
        r.register("w1")

    threads = [threading.Thread(target=re_register) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Only one entry survives (id is unique), but no exception was raised.
    snaps = r.list_active()
    assert len(snaps) == 1
    assert snaps[0].worker_id == "w1"
