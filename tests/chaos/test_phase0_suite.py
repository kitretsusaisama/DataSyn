"""Chaos tests. Run in `tests/chaos/` and via `python -m dataSyn chaos run --suite phase0`."""

from __future__ import annotations

import pytest

from dataSyn.chaos import run_suite

pytestmark = pytest.mark.chaos


def test_phase0_suite_passes() -> None:
    rc = run_suite("phase0")
    assert rc == 0, "phase0 chaos suite must pass"
