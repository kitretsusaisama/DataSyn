"""Unit tests for dataSyn.orchestration.manifest (manifest FSM + CAS)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import pytest

from dataSyn.fsm import BatchState
from dataSyn.orchestration.manifest import Manifest
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_initialize_is_idempotent() -> None:
    s = FakeStorage()
    m = Manifest(s)
    snap1 = m.initialize()
    snap2 = m.initialize()
    assert snap1.version == snap2.version
    assert len(snap1.batches) == len(snap2.batches) > 0


def test_claim_returns_first_pending() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a", "b"])
    b = m.claim("w1", lease_s=60)
    assert b is not None
    assert b.state == BatchState.CLAIMED
    assert b.owner == "w1"
    assert b.attempt == 1


def test_claim_returns_none_when_no_pending() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    m.claim("w1", lease_s=60)
    assert m.claim("w2", lease_s=60) is None


def test_heartbeat_advances_to_running_and_renews_lease() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    b = m.claim("w1", lease_s=60)
    assert b is not None
    assert m.heartbeat(b.id, lease_s=120)
    snap = m.read()
    target = next(x for x in snap.batches if x.id == b.id)
    assert target.state == BatchState.RUNNING


def test_complete_terminates_batch() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    b = m.claim("w1", lease_s=60)
    m.heartbeat(b.id, lease_s=60)
    assert m.complete(b.id, records_total=5, records_done=5)
    snap = m.read()
    target = next(x for x in snap.batches if x.id == b.id)
    assert target.state == BatchState.DONE
    assert target.records_total == 5


def test_fail_moves_to_failed() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    b = m.claim("w1", lease_s=60)
    m.heartbeat(b.id, lease_s=60)
    assert m.fail(b.id, error="boom")
    snap = m.read()
    target = next(x for x in snap.batches if x.id == b.id)
    assert target.state == BatchState.FAILED
    assert target.error == "boom"


def test_reclaim_stale_leases() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a", "b"])
    m.claim("w1", lease_s=60)
    future = datetime.now(UTC) + timedelta(minutes=10)
    reclaimed = m.reclaim_stale(now=future)
    assert len(reclaimed) == 1
    assert reclaimed[0].state == BatchState.PENDING


def test_reclaim_skips_active_leases() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    m.claim("w1", lease_s=60)
    past = datetime.now(UTC) - timedelta(minutes=5)
    assert m.reclaim_stale(now=past) == []


def test_concurrent_claim_each_batch_won_once() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a", "b", "c", "d"])
    winners: list[str | None] = []
    barrier = threading.Barrier(8)

    def worker(wid: str) -> None:
        barrier.wait()
        b = m.claim(wid, lease_s=30)
        winners.append(b.id if b else None)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(w for w in winners if w) == ["a", "b", "c", "d"]


def test_add_batches_appends_pending() -> None:
    s = FakeStorage()
    m = Manifest(s)
    m.initialize(batch_ids=["a"])
    snap = m.add_batches(3)
    assert len(snap.batches) == 4
    states = [b.state for b in snap.batches]
    assert states.count(BatchState.PENDING) == 4
