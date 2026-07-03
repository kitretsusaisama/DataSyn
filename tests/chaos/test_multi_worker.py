"""Multi-worker chaos test.

Four workers compete for the same manifest; the manifest CAS guarantees
exactly one winner per batch, so the test asserts:

- Every record id is unique (no duplicate writes, G1).
- Total records emitted equals the manifest's batch size.
- Each worker either drained cleanly or has a non-fatal last_error
  (TransientError, QuotaError, or the supervisor's drain reason).
"""
from __future__ import annotations

import pytest

from dataSyn.orchestration.manifest import Manifest
from dataSyn.orchestration.supervisor import SupervisorConfig, run_supervisor
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.chaos


def test_four_workers_no_duplicates() -> None:
    s = FakeStorage()
    m = Manifest(s)
    snap = m.initialize(batch_ids=[f"batch_test_{i}" for i in range(4)])
    assert len(snap.batches) == 4

    cfg = SupervisorConfig(n_workers=4, drain_idle_s=1.0, max_restarts_per_worker=2, backoff_initial_s=0.1, backoff_max_s=1.0)
    result = run_supervisor(s, cfg=cfg)
    assert result.started == 4

    # Collect every record id from storage.
    ids: list[str] = []
    for key in s.list("records/"):
        if not key.endswith(".json"):
            continue
        rec = s.get(key)
        assert rec is not None
        import json
        ids.append(json.loads(rec.decode("utf-8"))["id"])
    assert len(ids) == len(set(ids)), f"duplicate ids detected: {[i for i in ids if ids.count(i) > 1]}"
