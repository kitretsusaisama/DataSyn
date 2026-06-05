"""Golden regression tests. Fixed seed → exact-match counts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataSyn.orchestration.worker import run_smoke
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.golden


def test_smoke_50_records_deterministic_counts() -> None:
    s = FakeStorage()
    r1 = run_smoke(s, worker_id="g1", n_records=50)
    s2 = FakeStorage()
    r2 = run_smoke(s2, worker_id="g2", n_records=50)
    assert r1.records_emitted == r2.records_emitted
    assert r1.batches_claimed == r2.batches_claimed
    assert r1.records_emitted == 50


def test_smoke_idempotent_against_storage() -> None:
    s = FakeStorage()
    r1 = run_smoke(s, worker_id="g1", n_records=10)
    # Run again on the same storage; new records use unique nonces, so all 10 are new.
    r2 = run_smoke(s, worker_id="g1", n_records=10)
    assert r2.records_emitted == 10
    assert r1.records_emitted == 10


def test_golden_smoke_audit_outputs(tmp_path: Path) -> None:
    """Smoke run produces records; audit produces a stable report shape."""
    s = FakeStorage()
    r = run_smoke(s, worker_id="g", n_records=20)
    assert r.records_emitted == 20

    from dataSyn.audit.bias import audit_bias
    records = []
    for key in s.list("records/"):
        records.append(json.loads(s.get(key).decode("utf-8")))  # type: ignore[union-attr]
    report = audit_bias(records)
    assert report.record_count == 20
    assert "math" in report.model_mix or len(report.model_mix) >= 1
