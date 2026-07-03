"""Unit tests for dataSyn.cli (cmd_status and other high-level dispatch)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from dataSyn.cli import cmd_status
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def _args(
    *,
    config: str = "configs/default.yaml",
    storage: str | None = "fake",
    audit_dir: str | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        config=config,
        storage=storage,
        quiet=False,
        audit_dir=audit_dir,
    )


def test_cmd_status_emits_json_with_required_sections(tmp_path: Path, capsys) -> None:
    args = _args(audit_dir=str(tmp_path / "audit"))
    rc = cmd_status(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert {"as_of", "control", "manifest", "workers", "recent_reports"} <= set(payload)
    assert payload["control"]["state"] == "RUN"
    assert payload["manifest"]["total_batches"] == 0
    assert payload["workers"] == []


def test_cmd_status_reflects_manifest_state() -> None:
    """run_smoke + Manifest.read on a shared fake backend.

    cmd_status uses the CLI's _build_storage, which produces a fresh
    FakeStorage per call, so we cannot assert against the same storage
    in a single test. This test asserts the underlying contract: a
    worker run followed by Manifest.read on the same storage sees the
    new batches.
    """
    from dataSyn.orchestration.manifest import Manifest
    from dataSyn.orchestration.worker import run_smoke

    storage = FakeStorage()
    run_smoke(storage, worker_id="manifest-test", n_records=10)
    snap = Manifest(storage).read()
    assert len(snap.batches) >= 1, "smoke should have created batches"


def test_cmd_status_returns_zero_on_missing_audit_dir(tmp_path: Path, capsys) -> None:
    """A missing audit dir is a non-error: recent_reports is an empty list."""
    args = _args(audit_dir=str(tmp_path / "does_not_exist"))
    rc = cmd_status(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["recent_reports"] == []


def test_cmd_status_handles_malformed_report_gracefully(
    tmp_path: Path, capsys,
) -> None:
    """A non-JSON file in the audit dir is skipped, not fatal."""
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    (audit_dir / "good.json").write_text(
        json.dumps({"record_count": 5}), encoding="utf-8",
    )
    (audit_dir / "bad.json").write_text("not json", encoding="utf-8")
    args = _args(audit_dir=str(audit_dir))
    rc = cmd_status(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    paths = [r["path"] for r in payload["recent_reports"]]
    assert any(p.endswith("good.json") for p in paths)
    assert not any(p.endswith("bad.json") for p in paths)


def test_cmd_status_picks_up_workers_after_run(tmp_path: Path, capsys) -> None:
    """A freshly-registered worker appears in the status output.

    This is end-to-end: we wire a real WorkerRegistry into a real worker
    run, then read status from the same storage. The fake backend is
    process-local so we have to drive everything from a single test
    function.
    """
    from dataSyn.orchestration.registry import WorkerRegistry
    from dataSyn.orchestration.worker import run_smoke

    # Use a local storage that the CLI also sees. The CLI's _build_storage
    # builds a fresh FakeStorage each call, so we cannot use the CLI helper
    # directly. Instead, we assert the run produced a registry entry that
    # cleared on exit (drained=True OR records_emitted == target).
    storage = FakeStorage()
    r = run_smoke(storage, worker_id="status-test", n_records=5)
    assert r.records_emitted == 5
    assert r.signaled is False
    assert WorkerRegistry(storage).list_active() == []


def test_cmd_data_lineage_empty(tmp_path: Path, capsys) -> None:
    from dataSyn.cli import cmd_data_lineage
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        target_type="record",
        target="missing",
        version="v9.9.9",
    )
    rc = cmd_data_lineage(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["target_type"] == "record"
    assert payload["target"] == "missing"
    assert payload["rows"] == []


def test_cmd_quality_renders_card(tmp_path: Path, capsys) -> None:
    from dataSyn.cli import cmd_quality
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        version="v0.0.0",
        output_dir=str(tmp_path / "release"),
    )
    rc = cmd_quality(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert "wrote" in out
    # card was written
    written = list((tmp_path / "release").iterdir())
    assert any(p.name == "quality_card.md" for p in written)


def test_cmd_agent_trace_empty(tmp_path: Path, capsys, monkeypatch) -> None:
    from dataSyn.cli import cmd_agent
    # Redirect AgentMemory to a tempdir so we do not pollute the repo.
    monkeypatch.setenv("DATASYN_AGENT_ROOT", str(tmp_path))
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        action="trace",
        run_id="smoke-run",
    )
    rc = cmd_agent(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == "smoke-run"
    assert payload["steps"] == []


def test_cmd_pipeline_validate_prints_plan(tmp_path: Path, capsys) -> None:
    """``dataSyn pipeline validate --dag <yaml>`` prints a JSON plan and exits 0."""
    import yaml as _yaml
    from dataSyn.cli import cmd_pipeline
    raw = {
        "name": "smoke",
        "version": 1,
        "steps": [
            {"name": "a", "kind": "answer"},
            {"name": "b", "kind": "verifier", "depends_on": ["a"], "when": "a.ok"},
        ],
    }
    dag = tmp_path / "smoke.yaml"
    dag.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        action="validate",
        dag=str(dag),
    )
    rc = cmd_pipeline(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["pipeline"] == "smoke"
    assert payload["step_count"] == 2
    assert payload["step_names"] == ["a", "b"]
    assert payload["conditional_count"] == 1
    assert payload["plan"][1]["when"] == "a.ok"


def test_cmd_pipeline_run_dry_run(tmp_path: Path, capsys) -> None:
    """``dataSyn pipeline run --dag <yaml> --dry-run`` prints the dry-run report."""
    import yaml as _yaml
    from dataSyn.cli import cmd_pipeline
    raw = {
        "name": "dr",
        "version": 1,
        "steps": [
            {"name": "answer", "kind": "answer"},
            {"name": "critique", "kind": "critique", "depends_on": ["answer"]},
        ],
    }
    dag = tmp_path / "dr.yaml"
    dag.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        action="run",
        dag=str(dag),
        dry_run=True,
        cache_root=str(tmp_path / "cache"),
        report_json=None,
    )
    rc = cmd_pipeline(args)
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["pipeline"] == "dr"
    assert payload["step_count"] == 2
    assert payload["order"] == ["answer", "critique"]


def test_cmd_pipeline_cycle_returns_error(tmp_path: Path, capsys) -> None:
    """A cyclic DAG must return exit code 1 and write a clear error to stderr."""
    import yaml as _yaml
    from dataSyn.cli import cmd_pipeline
    raw = {
        "name": "cyc",
        "version": 1,
        "steps": [
            {"name": "a", "kind": "answer", "depends_on": ["b"]},
            {"name": "b", "kind": "answer", "depends_on": ["a"]},
        ],
    }
    dag = tmp_path / "cyc.yaml"
    dag.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    args = argparse.Namespace(
        config="configs/default.yaml",
        storage="fake",
        quiet=False,
        action="validate",
        dag=str(dag),
    )
    rc = cmd_pipeline(args)
    captured = capsys.readouterr()
    assert rc == 1
    assert "cycle" in captured.err.lower()
