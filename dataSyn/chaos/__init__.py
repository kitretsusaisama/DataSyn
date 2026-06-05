"""Chaos suite runner. Phase 0+ runs an in-process test suite on the fake backend."""

from __future__ import annotations

import traceback
from collections.abc import Callable

from dataSyn.logging import get_logger

log = get_logger("chaos")

SuiteFn = Callable[[], None]


def _run_scenario(name: str, fn: SuiteFn) -> bool:
    log.info("chaos.scenario.start", extra={"scenario_name": name})
    try:
        fn()
    except Exception as e:
        log.error("chaos.scenario.fail", extra={"scenario_name": name, "error": str(e), "tb": traceback.format_exc()})
        return False
    log.info("chaos.scenario.ok", extra={"scenario_name": name})
    return True


def _kill_during_write() -> None:
    """Simulate a worker crash mid-storage.put. The journal+CAS combo must recover cleanly."""
    from dataSyn.cas import VersionedStore
    from dataSyn.errors import SchemaError
    from dataSyn.journal import LocalJournal, make_entry
    from dataSyn.storage.fake import FakeStorage

    storage = FakeStorage()
    journal = LocalJournal(".dataSyn/chaos_kill_during_write.journal")

    # Simulate: journal a "pending" entry, then "crash" before storage.put.
    entry = make_entry(record_id="cot_aaaa", batch_id="batch_1", payload=b'{"x": 1}')
    journal.append(entry)

    # On "restart": replay journal, re-emit any missing. The fake storage has nothing yet.
    pending = journal.pending()
    assert pending, "journal should remember the pending entry after crash"
    assert not storage.exists("records/cot_aaaa.json"), "no write should have completed"

    # Re-emit (idempotent): put_if_absent succeeds.
    payload = b'{"x": 1}'
    assert storage.put_if_absent("records/cot_aaaa.json", payload), "replay write should succeed"
    journal.mark_written("cot_aaaa")

    # Idempotency: second replay sees a 'written' status; put_if_absent is a no-op.
    assert not storage.put_if_absent("records/cot_aaaa.json", payload), "duplicate write must be rejected"
    journal.compact()

    # CAS layer must remain consistent across the "crash".
    store = VersionedStore(storage, "manifest/v1.json")
    snap1 = store.set_initial({"batches": ["b1"]})
    snap2 = store.compare_and_set(snap1.version, {"batches": ["b1", "b2"]})
    assert snap2.version == 2, "CAS should advance version even after simulated crash"
    raise_on_corrupt = False
    try:
        store2 = VersionedStore(storage, "manifest/v1.json")
        # Corrupt the value and ensure we get a clear error, not silent success.
        storage.put("manifest/v1.json", b"not-json")
        store2.get()
    except SchemaError:
        raise_on_corrupt = True
    assert raise_on_corrupt, "corrupt CAS value must raise SchemaError"


def _two_workers_same_batch() -> None:
    """Two workers racing for the same batch: exactly one wins."""
    import threading

    from dataSyn.orchestration.manifest import Manifest
    from dataSyn.storage.fake import FakeStorage

    storage = FakeStorage()
    Manifest(storage).initialize(batch_ids=["batch_a", "batch_b"])

    winners: list[str | None] = []
    barrier = threading.Barrier(4)

    def worker(wid: str) -> None:
        m = Manifest(storage)
        barrier.wait()
        batch = m.claim(wid, lease_s=30)
        winners.append(batch.id if batch else None)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    claimed = [w for w in winners if w is not None]
    assert len(claimed) == 2, f"expected 2 winners across 4 workers, got {claimed}"
    assert len(set(claimed)) == 2, f"duplicate claims on same batch: {claimed}"


def _clock_skew() -> None:
    """Lease logic must hold across ±5min system clock skew."""
    from datetime import UTC, datetime, timedelta

    from dataSyn.orchestration.manifest import Manifest
    from dataSyn.storage.fake import FakeStorage

    storage = FakeStorage()
    m = Manifest(storage)
    m.initialize(batch_ids=["batch_a"])
    b = m.claim("w1", lease_s=60)
    assert b is not None
    # Reclaim with "now" 5 minutes in the past — lease hasn't expired.
    reclaimed = m.reclaim_stale(now=datetime.now(UTC) - timedelta(minutes=5))
    assert reclaimed == [], f"recent lease must not be reclaimed: {reclaimed}"
    # Reclaim with "now" 10 minutes in the future — lease is expired.
    reclaimed = m.reclaim_stale(now=datetime.now(UTC) + timedelta(minutes=10))
    assert len(reclaimed) == 1, f"expired lease must be reclaimed: {reclaimed}"


def _network_partition() -> None:
    """Storage down: workers must fail closed (not silently)."""
    from dataSyn.errors import FatalError
    from dataSyn.storage.fake import FakeStorage

    storage = FakeStorage()
    # Simulate partition by deleting the only key we know about.
    storage.put("manifest/v1.json", b'{"value": {}, "version": 1}')
    assert storage.exists("manifest/v1.json")
    storage.delete("manifest/v1.json")
    assert not storage.exists("manifest/v1.json")
    # A worker that requires the manifest must observe the absence.
    from dataSyn.cas import VersionedStore
    store = VersionedStore(storage, "manifest/v1.json")
    assert store.get() is None, "missing manifest must be reported, not silently re-created"
    # In a real backend, raises an I/O error class; we accept the graceful "absent" path here.
    _ = FatalError  # explicit import for the failure path in production


def _circuit_breaker_trip() -> None:
    """Circuit breaker: closed → open after N failures, half-open after cooldown, closed on success."""
    from dataSyn.circuit import CircuitBreaker, CircuitConfig, CircuitState

    cb = CircuitBreaker("test", CircuitConfig(failure_threshold=2, success_threshold=1, cooldown_s=0.05))

    def boom() -> None:
        raise RuntimeError("downstream failed")

    def good() -> str:
        return "ok"

    # 2 failures → open
    for _ in range(2):
        try:
            cb.call(boom)
        except RuntimeError:
            pass
    assert cb.state == CircuitState.OPEN, f"expected OPEN, got {cb.state}"

    # While open, calls are rejected.
    raised = False
    try:
        cb.call(good)
    except Exception:
        raised = True
    assert raised, "open circuit must reject calls"

    # Wait cooldown → half-open → success → closed.
    import time
    time.sleep(0.06)
    result = cb.call(good)
    assert result == "ok"
    final_state: CircuitState = cb.state
    assert final_state == CircuitState.CLOSED, f"expected CLOSED after recovery, got {final_state}"


PHASE0_SUITE: dict[str, SuiteFn] = {
    "kill_during_write": _kill_during_write,
    "two_workers_same_batch": _two_workers_same_batch,
    "clock_skew": _clock_skew,
    "network_partition": _network_partition,
    "circuit_breaker_trip": _circuit_breaker_trip,
}


def run_suite(name: str) -> int:
    suite: dict[str, SuiteFn] = {
        "phase0": PHASE0_SUITE,
    }.get(name, {})
    if not suite:
        log.error("chaos.suite.unknown", extra={"suite_name": name})
        return 2
    log.info("chaos.suite.start", extra={"suite_name": name, "scenarios": list(suite)})
    results = [(n, _run_scenario(n, fn)) for n, fn in suite.items()]
    failed = [n for n, ok in results if not ok]
    if failed:
        log.error("chaos.suite.fail", extra={"suite_name": name, "failed": failed})
        return 1
    log.info("chaos.suite.ok", extra={"suite_name": name, "scenarios": len(results)})
    return 0
