"""Unit tests for dataSyn.control_plane (RUN/PAUSE/DRAIN)."""

from __future__ import annotations

import pytest

from dataSyn.control_plane import ControlPoller, ShouldStop, get_state, set_state
from dataSyn.fsm import ControlState
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_initial_state_is_run() -> None:
    s = FakeStorage()
    snap = get_state(s)
    assert snap.state == ControlState.RUN


def test_set_state_advances() -> None:
    s = FakeStorage()
    set_state(s, ControlState.PAUSE, updated_by="test", reason="manual")
    snap = get_state(s)
    assert snap.state == ControlState.PAUSE
    assert snap.updated_by == "test"
    assert snap.reason == "manual"


def test_set_state_idempotent() -> None:
    s = FakeStorage()
    set_state(s, ControlState.PAUSE, updated_by="test")
    snap1 = get_state(s)
    set_state(s, ControlState.PAUSE, updated_by="test2")
    snap2 = get_state(s)
    assert snap2.version == snap1.version
    assert snap2.updated_by == "test"


def test_set_state_records_run_after_pause() -> None:
    s = FakeStorage()
    set_state(s, ControlState.PAUSE, updated_by="t")
    set_state(s, ControlState.RUN, updated_by="t")
    assert get_state(s).state == ControlState.RUN


def test_poller_returns_continue_on_run() -> None:
    s = FakeStorage()
    p = ControlPoller(s, poll_interval_s=0.01)
    assert p.check() == ShouldStop.CONTINUE


def test_poller_returns_pause() -> None:
    s = FakeStorage()
    set_state(s, ControlState.PAUSE, updated_by="t")
    p = ControlPoller(s, poll_interval_s=0.01)
    p.invalidate()
    assert p.check() == ShouldStop.PAUSE


def test_poller_returns_drain() -> None:
    s = FakeStorage()
    set_state(s, ControlState.DRAIN, updated_by="t")
    p = ControlPoller(s, poll_interval_s=0.01)
    p.invalidate()
    assert p.check() == ShouldStop.DRAIN


def test_poller_caches_within_interval() -> None:
    s = FakeStorage()
    p = ControlPoller(s, poll_interval_s=10.0)
    _ = p.check()
    set_state(s, ControlState.PAUSE, updated_by="t")
    # Cache still hits.
    assert p.check() == ShouldStop.CONTINUE
    p.invalidate()
    assert p.check() == ShouldStop.PAUSE
