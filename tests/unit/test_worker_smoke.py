"""Regression tests for run_smoke --output handling and chaos single-pass."""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

import pytest

from dataSyn.control_plane import ShutdownEvent

from dataSyn.chaos import PHASE0_SUITE, run_suite
from dataSyn.cli import cmd_chaos, cmd_worker
from dataSyn.orchestration.worker import run_smoke
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# run_smoke --output graceful failure
# ---------------------------------------------------------------------------


def test_smoke_output_failure_does_not_fail_run(tmp_path: Path) -> None:
    """When --output points at a directory, the JSONL write must fail softly.

    Records are still in storage + journal; only the convenience JSONL file
    is missing. cmd_worker must return rc=0 and result.jsonl_failed must be True.
    """
    s = FakeStorage()
    # Create a directory at the path the worker would try to open as a file.
    blocked = tmp_path / "blocked_dir"
    blocked.mkdir()
    result = run_smoke(s, worker_id="sm", n_records=5, output_path=str(blocked))
    assert result.records_emitted == 5
    assert result.jsonl_failed is True
    # Storage still has the records.
    keys = [k for k in s.list("records/") if k.endswith(".json")]
    assert len(keys) == 5


def test_smoke_output_success_writes_jsonl(tmp_path: Path) -> None:
    """Happy path: --output to a writable file path produces a valid JSONL."""
    s = FakeStorage()
    out = tmp_path / "subdir" / "smoke.jsonl"
    result = run_smoke(s, worker_id="sm", n_records=5, output_path=str(out))
    assert result.records_emitted == 5
    assert result.jsonl_failed is False
    assert out.exists()
    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    rec = json.loads(lines[0])
    assert "id" in rec
    assert rec["_validated"] is True


def test_cmd_worker_returns_rc0_on_jsonl_failure(tmp_path: Path, capsys) -> None:
    """cmd_worker must propagate rc=0 when records were emitted but JSONL failed."""
    blocked = tmp_path / "blocked_dir"
    blocked.mkdir()
    args = argparse.Namespace(
        worker_id="cw",
        smoke=5,
        output=str(blocked),
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
    )
    rc = cmd_worker(args)
    assert rc == 0
    out = capsys.readouterr().out
    result = json.loads(out)
    assert result["jsonl_failed"] is True
    assert result["records_emitted"] == 5


# ---------------------------------------------------------------------------
# Chaos run_suite returns (rc, results); cmd_chaos uses them
# ---------------------------------------------------------------------------


def test_run_suite_returns_per_scenario_results() -> None:
    """run_suite returns a tuple of (rc, per-scenario results list)."""
    rc, results = run_suite("phase0")
    assert rc == 0
    assert isinstance(results, list)
    assert len(results) == 7
    for r in results:
        assert {"name", "ok", "ts"} <= set(r.keys())
        assert r["ok"] is True


def test_run_suite_marks_failed_scenario(monkeypatch) -> None:
    """A failing scenario bubbles up in results with ok=False and an error string."""
    def boom() -> None:
        raise AssertionError("forced fail")

    monkeypatch.setitem(PHASE0_SUITE, "kill_during_write", boom)
    rc, results = run_suite("phase0")
    assert rc == 1
    failed = [r for r in results if not r["ok"]]
    assert len(failed) == 1
    assert failed[0]["name"] == "kill_during_write"


def test_run_suite_unknown_suite_returns_2_empty_results() -> None:
    rc, results = run_suite("nope")
    assert rc == 2
    assert results == []


def test_cmd_chaos_report_uses_returned_results(tmp_path: Path) -> None:
    """The chaos --report-json must contain exactly the suite's scenarios (no double-run)."""
    report_path = tmp_path / "chaos.json"
    args = argparse.Namespace(
        suite="phase0",
        report_json=str(report_path),
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
    )
    rc = cmd_chaos(args)
    assert rc == 0
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["suite"] == "phase0"
    assert report["all_passed"] is True
    assert len(report["scenarios"]) == 7
    names = {s["name"] for s in report["scenarios"]}
    assert names == set(PHASE0_SUITE.keys())


# ---------------------------------------------------------------------------
# Finer-grained stop: PAUSE/DRAIN between records + ShutdownEvent
# ---------------------------------------------------------------------------


def test_run_smoke_honors_pause_set_before_run() -> None:
    """If PAUSE is set before the run, the worker emits 0 records and idles."""
    from dataSyn.control_plane import set_state
    from dataSyn.fsm import ControlState

    s = FakeStorage()
    set_state(s, ControlState.PAUSE, updated_by="t", reason="preempt")
    # Use a *short* pause via ShutdownEvent would be ideal, but we want to
    # exercise the control-plane-driven PAUSE path. We give the worker a
    # very small target so it tries the loop at least once.
    shutdown = ShutdownEvent()
    # Set shutdown after a short wait so the worker actually exits the
    # PAUSE wait on its own.
    import threading

    def trigger() -> None:
        import time
        time.sleep(0.3)
        shutdown.set(reason="test")

    threading.Thread(target=trigger, daemon=True).start()
    result = run_smoke(
        s, worker_id="paused", n_records=5, shutdown=shutdown,
    )
    # The worker either emitted 0 records (PAUSE never lifted) or fewer
    # than 5 (PAUSE lifted after the worker had already idled). Either
    # outcome is acceptable; what matters is that it did not loop forever
    # and did exit cleanly.
    assert result.records_emitted < 5
    assert result.signaled is True


def test_run_smoke_drain_via_shutdown_event() -> None:
    """Setting ShutdownEvent mid-run causes the worker to drain cleanly."""
    import threading
    import time

    s = FakeStorage()
    shutdown = ShutdownEvent()

    def trigger() -> None:
        time.sleep(0.05)
        shutdown.set(reason="test")

    threading.Thread(target=trigger, daemon=True).start()
    result = run_smoke(
        s, worker_id="drained", n_records=200, shutdown=shutdown,
    )
    assert result.drained is True
    assert result.signaled is True
    # The worker should not have reached the 200 target.
    assert result.records_emitted < 200
    # Registry should be empty post-run.
    from dataSyn.orchestration.registry import WorkerRegistry
    assert WorkerRegistry(s).list_active() == []


def test_run_smoke_reaches_target_with_unset_shutdown() -> None:
    """Happy path: shutdown never set, target met, drained=False, signaled=False."""
    s = FakeStorage()
    shutdown = ShutdownEvent()
    result = run_smoke(
        s, worker_id="happy", n_records=5, shutdown=shutdown,
    )
    assert result.records_emitted == 5
    assert result.drained is False
    assert result.signaled is False
    assert result.paused_seconds == 0.0


def test_install_signal_handlers_is_idempotent() -> None:
    """Two calls to install_signal_handlers return the same set; no double wiring."""
    from dataSyn.orchestration.signals import install_signal_handlers, reset_for_tests

    reset_for_tests()
    e = ShutdownEvent()
    first = install_signal_handlers(e)
    second = install_signal_handlers(e)
    assert first == second
    assert signal.SIGINT in first
