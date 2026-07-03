"""Chaos tests. Run in `tests/chaos/` and via `python -m dataSyn chaos run --suite phase0`."""

from __future__ import annotations

import pytest

from dataSyn.chaos import run_suite

pytestmark = pytest.mark.chaos


def test_phase0_suite_passes() -> None:
    rc, results = run_suite("phase0")
    assert rc == 0, "phase0 chaos suite must pass"
    # run_suite returns one result per scenario; the suite has 7.
    assert len(results) == 7
    assert all(r["ok"] for r in results)
