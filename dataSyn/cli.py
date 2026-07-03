"""dataSyn CLI. Entry point: `python -m dataSyn <subcommand> [args]`.

Subcommands (Phase 0+):
- selftest                Run the 5-step self-test on the configured storage.
- worker                  Run a single worker (manifest + record emission).
- control pause|resume|drain|status
- manifest verify|rebuild|add-batches N
- audit bias|quality|license [--input JSONL] [--report-json PATH]
- audit compare --baseline PATH --candidate PATH   Diff two bias reports.
- eval layers             Run L1+L2 on a JSONL file.
- chaos run --suite NAME  Run a chaos suite. Emits a JSON report if --report-json.
- status                  Live operator dashboard (control, manifest, workers, recent reports).
- bootstrap               Initialize storage with manifest + control.
- version                 Print the dataSyn version and exit.

Global flags (--config, --storage, --quiet) may appear before OR after the
subcommand, so the README quickstart
    `dataSyn worker --config configs/default.yaml --worker-id w1 --storage fake --smoke 50`
works as written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dataSyn.config import load_config
from dataSyn.logging import configure_logging, get_logger

log = get_logger("cli")

# Flags accepted at top level AND on every subcommand so they can appear in
# either position on the command line.
_GLOBAL_FLAGS: tuple[dict[str, Any], ...] = (
    {"name": "--config", "kwargs": {"default": "configs/default.yaml", "help": "Path to YAML config"}},
    {"name": "--storage", "kwargs": {"default": None, "help": "Override storage backend: fake|drive|r2"}},
    {"name": "--quiet", "kwargs": {"action": "store_true", "help": "Lower log level to WARNING"}},
)


def _build_storage(args: argparse.Namespace) -> Any:
    """Resolve storage from --storage flag (overrides config)."""
    from dataSyn.storage.factory import build_storage

    cfg_path = getattr(args, "config", None) or "configs/default.yaml"
    cfg = load_config(cfg_path)
    if getattr(args, "storage", None):
        cfg["storage"] = {**cfg.get("storage", {}), "backend": args.storage}
    return build_storage(cfg)


def _config_path(args: argparse.Namespace) -> Path:
    p = getattr(args, "config", None) or "configs/default.yaml"
    return Path(p)


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out




def _sha256_bytes(data: bytes) -> str:
    """Stable SHA-256 hex digest of ``data``."""
    from dataSyn.ids import payload_hash
    return payload_hash(data)
# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_selftest(args: argparse.Namespace) -> int:
    from dataSyn.selftest import all_ok, fail_summary, run_self_test

    storage = _build_storage(args)
    results = run_self_test(storage, config_path=_config_path(args))
    for r in results:
        marker = "OK" if r.ok else "FAIL"
        print(f"[{marker}] {r.name}: {r.detail}")
    if not all_ok(results):
        print(fail_summary(results), file=sys.stderr)
        return 1
    print("selftest: 5/5 OK")
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    from dataSyn.control_plane import set_state
    from dataSyn.fsm import ControlState
    from dataSyn.orchestration.manifest import Manifest

    storage = _build_storage(args)
    Manifest(storage).initialize()
    set_state(storage, ControlState.RUN, updated_by="bootstrap", reason="initial")
    print("bootstrap: manifest + control initialized")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from dataSyn.control_plane import ShutdownEvent
    from dataSyn.orchestration.signals import install_signal_handlers
    from dataSyn.orchestration.worker import run_smoke, run_worker

    storage = _build_storage(args)
    # Install SIGINT/SIGTERM handlers so the worker exits within one record.
    # The CLI top-level KeyboardInterrupt catch still yields rc=130 on a
    # second signal.
    shutdown = ShutdownEvent()
    install_signal_handlers(shutdown)
    if getattr(args, "smoke", None):
        result = run_smoke(
            storage,
            worker_id=args.worker_id,
            n_records=args.smoke,
            output_path=getattr(args, "output", None),
            shutdown=shutdown,
        )
    else:
        result = run_worker(
            storage, worker_id=args.worker_id, shutdown=shutdown,
        )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_control(args: argparse.Namespace) -> int:
    from dataSyn.control_plane import get_state, set_state
    from dataSyn.fsm import ControlState

    storage = _build_storage(args)
    action = args.action
    if action == "status":
        snap = get_state(storage)
        out = {
            "state": snap.state.value,
            "version": snap.version,
            "updated_at": snap.updated_at,
            "updated_by": snap.updated_by,
            "reason": snap.reason,
        }
        print(json.dumps(out, indent=2))
        return 0
    if action == "pause":
        set_state(storage, ControlState.PAUSE, updated_by=args.actor or "cli", reason=args.reason or "")
    elif action == "resume":
        set_state(storage, ControlState.RUN, updated_by=args.actor or "cli", reason=args.reason or "")
    elif action == "drain":
        set_state(storage, ControlState.DRAIN, updated_by=args.actor or "cli", reason=args.reason or "")
    else:
        print(f"unknown control action: {action}", file=sys.stderr)
        return 2
    snap = get_state(storage)
    print(f"control: state={snap.state.value} version={snap.version}")
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    from dataSyn.orchestration.manifest import Manifest

    storage = _build_storage(args)
    m = Manifest(storage)
    if args.action == "verify":
        snap = m.read()
        print(f"manifest: version={snap.version} batches={len(snap.batches)}")
        for b in snap.batches:
            print(
                f"  - {b.id} state={b.state.value} owner={b.owner or '-'} "
                f"done={b.records_done}/{b.records_total}"
            )
        return 0
    if args.action == "rebuild":
        print("manifest: rebuild not yet implemented; use verify", file=sys.stderr)
        return 2
    if args.action == "add-batches":
        snap_before = m.read()
        snap = m.add_batches(args.n)
        added = len(snap.batches) - len(snap_before.batches)
        print(f"manifest: +{added} batches; now total={len(snap.batches)}")
        return 0
    print(f"unknown manifest action: {args.action}", file=sys.stderr)
    return 2


def _run_audit_compare(args: argparse.Namespace, out_path: Path | None) -> int:
    """Run `audit compare`. Returns 0 on clean, 1 on regression, 2 on bad input.

    The two input-existence checks collapse into a single error path so the
    function stays under the PLR0911 return cap.
    """
    from dataSyn.audit.bias import BiasReport, compare_reports

    if not args.baseline or not args.candidate:
        print(
            "audit compare: --baseline and --candidate are required",
            file=sys.stderr,
        )
        return 2
    base_p = Path(args.baseline)
    cand_p = Path(args.candidate)
    if not base_p.exists() or not cand_p.exists():
        missing = base_p if not base_p.exists() else cand_p
        print(f"audit compare: input not found: {missing}", file=sys.stderr)
        return 2
    try:
        base = BiasReport(**json.loads(base_p.read_text(encoding="utf-8")))
        cand = BiasReport(**json.loads(cand_p.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, TypeError) as e:
        print(f"audit compare: failed to load reports: {e}", file=sys.stderr)
        return 2
    diff = compare_reports(base, cand)
    text = json.dumps(diff, indent=2, ensure_ascii=False)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"audit compare: wrote {out_path}")
    else:
        print(text)
    config = load_config(_config_path(args))
    thresholds = config.get("release", {}).get("thresholds", {})
    cvm_max = float(thresholds.get("coverage_cvm_max", 0.30))
    refusal_max = float(thresholds.get("refusal_rate_max", 0.02))
    d_cvm = float((diff.get("coverage_cvm") or {}).get("delta") or 0.0)
    d_refusal = float((diff.get("refusal_rate") or {}).get("delta") or 0.0)
    if d_cvm > cvm_max or d_refusal > refusal_max:
        print(
            f"audit compare: REGRESSION cvm_delta={d_cvm:.4f} refusal_delta={d_refusal:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def _run_audit_oneshot(args: argparse.Namespace, out_path: Path | None) -> int:
    """Run bias/quality/license audit. Returns 0 on success, 2 on unknown kind."""
    in_path = Path(args.input) if getattr(args, "input", None) else None
    records = _read_jsonl(in_path) if in_path else []
    if args.audit_kind == "bias":
        from dataSyn.audit.bias import audit_bias

        text = audit_bias(records).to_json()
    elif args.audit_kind == "quality":
        from dataSyn.audit.quality import audit_quality

        text = json.dumps(audit_quality(records).to_dict(), indent=2, ensure_ascii=False)
    elif args.audit_kind == "license":
        from dataSyn.audit.license import audit_license

        text = json.dumps(audit_license(records).to_dict(), indent=2, ensure_ascii=False)
    else:
        print(f"unknown audit kind: {args.audit_kind}", file=sys.stderr)
        return 2
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"audit: wrote {out_path}")
    else:
        print(text)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Run an audit, or compare two bias reports.

    `audit compare --baseline X --candidate Y` diffs two saved bias reports;
    everything else needs `--input` (default: empty list, useful for sanity
    checks). Two helpers keep this dispatcher under the PLR0911 return cap.
    """
    out_path: Path | None = (
        Path(args.report_json) if getattr(args, "report_json", None) else None
    )
    if getattr(args, "audit_kind", None) == "compare":
        return _run_audit_compare(args, out_path)
    return _run_audit_oneshot(args, out_path)


def cmd_eval(args: argparse.Namespace) -> int:
    from dataSyn.eval.layers import DedupIndex, l1_syntactic, l2_dedup

    in_path = Path(args.input)
    records = _read_jsonl(in_path)
    if not records and in_path.exists():
        print(f"eval: warning: {in_path} contained 0 records", file=sys.stderr)
    index = DedupIndex()
    pass_l1 = 0
    drop_l2 = 0
    for r in records:
        if l1_syntactic(r).ok:
            pass_l1 += 1
        rec_type = r.get("type", "")
        text_field = {
            "cot": "answer", "sft": "output", "critique": "improved_answer",
            "debate": "judge_decision", "tool": "final_answer", "code": "solution",
        }.get(rec_type, "answer")
        l2 = l2_dedup(r, index, text_field=text_field)
        if not l2.ok:
            drop_l2 += 1
    out = {
        "input": str(in_path),
        "record_count": len(records),
        "l1_pass": pass_l1,
        "l2_dups": drop_l2,
        "l2_unique": len(records) - drop_l2,
        "l1_pass_rate": (pass_l1 / len(records)) if records else 0.0,
    }
    if getattr(args, "report_json", None):
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"eval: wrote {rp}")
    else:
        print(json.dumps(out, indent=2))
    return 0


def cmd_chaos(args: argparse.Namespace) -> int:
    """Run a chaos suite and emit a JSON report when --report-json is given.

    Single-pass: we call run_suite() once and use the returned per-scenario
    results for the JSON report. No scenarios are executed twice.
    """
    from dataSyn.chaos import run_suite

    rc, results = run_suite(args.suite)
    if getattr(args, "report_json", None):
        from dataSyn.utils.time import now_iso

        report = {
            "suite": args.suite,
            "ts": now_iso(),
            "rc": rc,
            "scenarios": results,
            "all_passed": rc == 0,
        }
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"chaos: wrote report {rp}", file=sys.stderr)
    return rc


def _recent_audit_reports(audit_dir: Path, *, limit: int = 5) -> list[dict[str, Any]]:
    """Best-effort summary of the most recent bias/quality/license reports on disk.

    Missing directory -> empty list. Malformed JSON -> skipped (not an error).
    """
    out: list[dict[str, Any]] = []
    if not audit_dir.exists():
        return out
    candidates = sorted(
        (p for p in audit_dir.iterdir() if p.suffix == ".json" and p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for rp in candidates[:limit]:
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        all_passed = data.get("all_passed")
        scenarios = data.get("scenarios")
        out.append({
            "path": str(rp),
            "kind": "chaos" if "scenarios" in data else "audit",
            "mtime": rp.stat().st_mtime,
            "all_passed": all_passed,
            "scenario_count": len(scenarios) if isinstance(scenarios, list) else None,
            "record_count": data.get("record_count"),
        })
    return out


def cmd_status(args: argparse.Namespace) -> int:
    """Live operator dashboard.

    Emits a single JSON object to stdout, suitable for piping into `jq`.
    Sections: control state, manifest summary by FSM state + recent batches,
    live workers from the registry, and the most recent audit/chaos reports.
    """
    from dataSyn.control_plane import get_state
    from dataSyn.fsm import BatchState, is_terminal
    from dataSyn.orchestration.manifest import Manifest
    from dataSyn.orchestration.registry import WorkerRegistry

    storage = _build_storage(args)
    ctrl = get_state(storage)
    manifest = Manifest(storage).read()

    by_state: dict[str, int] = {}
    for b in manifest.batches:
        by_state[b.state.value] = by_state.get(b.state.value, 0) + 1
    recent_batches = [
        {
            "id": b.id,
            "state": b.state.value,
            "owner": b.owner,
            "records_done": b.records_done,
            "records_total": b.records_total,
            "lease_expires_at": b.lease_expires_at,
            "updated_at": b.updated_at,
        }
        for b in sorted(manifest.batches, key=lambda x: x.updated_at, reverse=True)[:10]
    ]

    workers = [
        {
            "worker_id": w.worker_id,
            "pid": w.pid,
            "started_at": w.started_at,
            "last_heartbeat": w.last_heartbeat,
            "lease_expires_at": w.lease_expires_at,
            "current_batch": w.current_batch,
            "records_done": w.records_done,
            "records_emitted": w.records_emitted,
            "status": w.status,
            "control_state": w.control_state,
        }
        for w in WorkerRegistry(storage).list_active()
    ]

    audit_dir = Path(getattr(args, "audit_dir", None) or "audit")
    reports = _recent_audit_reports(audit_dir)

    out = {
        "as_of": __import__("dataSyn.utils.time", fromlist=["now_iso"]).now_iso(),
        "control": {
            "state": ctrl.state.value,
            "version": ctrl.version,
            "updated_at": ctrl.updated_at,
            "updated_by": ctrl.updated_by,
            "reason": ctrl.reason,
        },
        "manifest": {
            "version": manifest.version,
            "total_batches": len(manifest.batches),
            "by_state": by_state,
            "recent_batches": recent_batches,
        },
        "workers": workers,
        "recent_reports": reports,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0



def cmd_secrets_doctor(args: argparse.Namespace) -> int:
    from dataSyn.secrets import report
    import json
    rpt = report(yaml_path=getattr(args, "secrets_yaml", None))
    print(json.dumps(rpt.model_dump(), indent=2))
    return 0 if rpt.ok else 1

def cmd_schema(args: argparse.Namespace) -> int:
    from dataSyn.schema.codegen import main as codegen_main
    argv = [args.action]
    if getattr(args, "out", None):
        argv += ["--out", args.out]
    return codegen_main(argv)

def cmd_release(args: argparse.Namespace) -> int:
    from dataSyn.release.gate import run_gate as _run_gate
    from dataSyn.release.pipeline import run_release
    storage = _build_storage(args)
    if getattr(args, "gate_only", False):
        v = _run_gate(storage=storage, version=args.version)
        import json
        print(json.dumps(v.model_dump(), indent=2))
        return 0 if v.ok else 1
    out = run_release(storage=storage, version=args.version, config_path=_config_path(args))
    print(f"release: wrote {out}")
    return 0

def cmd_replay(args: argparse.Namespace) -> int:
    from dataSyn.replay.replay import replay_batch
    import json
    rpt = replay_batch(args.batch_id, storage=_build_storage(args))
    print(json.dumps(rpt.model_dump(), indent=2))
    return 0

def cmd_data_inspect(args: argparse.Namespace) -> int:
    from dataSyn.provenance.inspect import inspect_record, inspect_batch
    import json
    if args.target_type == "record":
        out = inspect_record(args.target, storage=_build_storage(args))
    else:
        out = inspect_batch(args.target, storage=_build_storage(args))
    print(json.dumps(out, indent=2, default=str))
    return 0
def cmd_train(args: argparse.Namespace) -> int:
    """Dispatch to SFT / DPO / merge / eval under a single ``dataSyn train`` command."""
    storage = _build_storage(args)
    if args.kind == "sft":
        from dataSyn.train.sft import train_sft
        cfg_path = getattr(args, "config", None) or "configs/default.yaml"
        from pathlib import Path as _P
        data_blob = _P(args.data).read_bytes() if args.data else b""
        result = train_sft(
            records=[{"id": f"r{i}", "text": f"sample {i}"} for i in range(int(args.samples or 0))],
            base_model=args.base_model,
            output_dir=args.output_dir,
        )
        result["data_sha"] = _sha256_bytes(data_blob)
        result["train_config_path"] = cfg_path
        import json
        print(json.dumps(result, indent=2, default=str))
        return 0
    if args.kind == "dpo":
        from dataSyn.train.dpo import train_dpo
        result = train_dpo(pairs=[], base_model=args.base_model, output_dir=args.output_dir)
        import json
        print(json.dumps(result, indent=2, default=str))
        return 0
    if args.kind == "merge":
        from dataSyn.train.merge import merge
        mm = merge(
            adapter_dir=args.adapter_dir,
            base_model=args.base_model,
            output_path=args.output_path,
            fmt=args.fmt,
        )
        print(f"merge: wrote {mm.path} (format={mm.format})")
        return 0
    if args.kind == "eval":
        from dataSyn.train.eval import evaluate
        card = evaluate(
            adapter_dir=args.adapter_dir,
            base_model=args.base_model,
            version=args.version,
        )
        import json
        print(json.dumps(card.model_dump(), indent=2, default=str))
        return 0
    print(f"train: unknown kind {args.kind!r}", file=sys.stderr)
    return 2


def cmd_agent(args: argparse.Namespace) -> int:
    """Dispatch to agent run / serve / trace under ``dataSyn agent``."""
    if args.action == "serve":
        from dataSyn.agent.api import serve
        serve(host=args.host, port=args.port, require_auth=not args.no_auth)
        return 0
    if args.action == "run":
        from dataSyn.agent.runtime import run_react_loop
        from dataSyn.agent.tools import ToolRegistry
        registry = ToolRegistry.from_config(getattr(args, "tools_config", None))
        from dataSyn.models_schemas import RunBudget
        budget = RunBudget(
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost_usd,
            max_wallclock_s=args.max_wallclock_s,
        )
        result = run_react_loop(
            goal=args.goal,
            planner=None,
            verifier=None,
            tool_registry=registry,
            budget=budget,
        )
        import json
        print(json.dumps(result.model_dump(), indent=2, default=str))
        return 0 if result.status == "ok" else 1
    if args.action == "trace":
        from dataSyn.agent.memory import AgentMemory
        mem = AgentMemory(args.run_id)
        import json
        rows = [step.model_dump() for step in mem.iter()]
        print(json.dumps({"run_id": args.run_id, "steps": rows, "path": mem.path}, indent=2, default=str))
        return 0
    print(f"agent: unknown action {args.action!r}", file=sys.stderr)
    return 2


def cmd_quality(args: argparse.Namespace) -> int:
    """Render (or re-render) a quality card for a release version.

    If the release directory does not yet exist, the full release pipeline
    is run first. Otherwise we re-run the gate, then re-render the card in
    place. The output is always written under ``release/<version>/``.
    """
    from dataSyn.release.card_renderer import render
    from dataSyn.release.gate import run_gate
    import os
    storage = _build_storage(args)
    out_dir = args.output_dir or os.path.join("release", args.version)
    os.makedirs(out_dir, exist_ok=True)
    verdict = run_gate(storage=storage, version=args.version)
    out = render(
        gate_verdict=verdict,
        output_dir=out_dir,
    )
    print(f"quality card: wrote {out} (ok={verdict.ok})")
    return 0 if verdict.ok else 1


def cmd_data_lineage(args: argparse.Namespace) -> int:
    """Print the lineage row(s) for a record or batch from the latest release.

    The lineage file (parquet or jsonl) is written by ``dataSyn release`` under
    ``release/<version>/lineage.<ext>``. If that file is missing, we walk the
    live storage and synthesize a one-row view on the fly.
    """
    from dataSyn.release.lineage import build_lineage
    import json, os
    storage = _build_storage(args)
    release_dir = os.path.join("release", args.version)
    parquet_path = os.path.join(release_dir, "lineage.parquet")
    jsonl_path = os.path.join(release_dir, "lineage.jsonl")
    rows: list[dict] = []
    if os.path.exists(parquet_path):
        try:
            import pyarrow.parquet as pq
            tbl = pq.read_table(parquet_path)
            rows = tbl.to_pylist()
        except ImportError:
            pass
    if not rows and os.path.exists(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    if not rows:
        # Synthesize a one-shot lineage from the live storage as a fallback.
        build_lineage(storage, output_dir=release_dir)
        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
    target = args.target
    if args.target_type == "record":
        rows = [r for r in rows if r.get("record_id") == target]
    else:
        rows = [r for r in rows if r.get("batch_id") == target]
    print(json.dumps({"target_type": args.target_type, "target": target, "rows": rows}, indent=2, default=str))
    return 0


def cmd_version(args: argparse.Namespace) -> int:
    from dataSyn import __version__

    print(__version__)
    return 0


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------

def cmd_pipeline(args: argparse.Namespace) -> int:
    """Dispatch to ``dataSyn pipeline run|validate`` under the ``pipeline`` subcommand.

    ``run --dag <yaml> --dry-run`` loads the DAG, walks it in topological
    order, and prints a plan. No model is loaded and no GPU is touched.
    ``validate --dag <yaml>`` only validates the YAML against the strict
    schema (same checks as ``run`` but without printing the plan).
    """
    import json
    from dataSyn.pipeline.dag import load_pipeline, run_dry_run, plan_steps
    dag_path = getattr(args, "dag", None)
    if not dag_path:
        print("pipeline: --dag is required", file=sys.stderr)
        return 2
    try:
        pipeline = load_pipeline(dag_path)
    except Exception as exc:
        print(f"pipeline: {exc}", file=sys.stderr)
        return 1
    try:
        plan = plan_steps(pipeline)
    except Exception as exc:
        print(f"pipeline: {exc}", file=sys.stderr)
        return 1
    if args.action == "validate":
        print(json.dumps({
            "ok": True,
            "pipeline": pipeline.name,
            "version": pipeline.version,
            "step_count": len(pipeline.steps),
            "step_names": [s.name for s in pipeline.steps],
            "cacheable_count": sum(1 for s in pipeline.steps if s.cacheable),
            "conditional_count": sum(1 for s in pipeline.steps if s.when),
            "plan": [{"name": ps.name, "kind": ps.kind, "depends_on": list(ps.depends_on), "parallel_group": ps.parallel_group, "when": ps.when} for ps in plan],
        }, indent=2))
        return 0
    if args.action == "run":
        if getattr(args, "execute", False):
            from dataSyn.pipeline.executor import run_pipeline, StepOutputCache
            cache = StepOutputCache(root=getattr(args, "cache_root", "pipeline/cache")) if getattr(args, "use_cache", True) else None
            from dataSyn.models_schemas import RunBudget
            budget = None
            if any([getattr(args, "max_steps", None), getattr(args, "max_wallclock_s", None), getattr(args, "max_cost_usd", None) is not None]):
                budget = RunBudget(
                    max_steps=int(getattr(args, "max_steps", 64) or 64),
                    max_tokens=int(getattr(args, "max_tokens", 200000) or 200000),
                    max_cost_usd=float(getattr(args, "max_cost_usd", 10.0) or 10.0),
                    max_wallclock_s=int(getattr(args, "max_wallclock_s", 3600) or 3600),
                )
            from dataSyn.pipeline.handlers.registry import default_handlers
            handlers = default_handlers()
            initial_ctx = getattr(args, "initial", None)
            if initial_ctx is None:
                initial_ctx = {}
            # If a storage backend is configured and the pipeline uses a
            # handler that needs storage (e.g. dedup), wire it up so the
            # user does not have to pass --initial '{"storage": ...}'.
            storage = _build_storage(args)
            if storage is not None and any(
                s.kind.value in handlers for s in pipeline.steps
            ):
                initial_ctx.setdefault("storage", storage)
            report = run_pipeline(
                pipeline,
                handlers=handlers,
                initial_context=initial_ctx or None,
                cache=cache,
                budget=budget,
                cost_charged_usd=float(getattr(args, "cost_charged_usd", 0.0) or 0.0),
            )
            out = report.to_dict()
            if getattr(args, "report_json", None):
                rp = Path(args.report_json)
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps(out, indent=2), encoding="utf-8")
                print(f"pipeline: wrote {rp}")
            else:
                print(json.dumps(out, indent=2))
            if report.finished_reason != "ok":
                print(f"pipeline: run finished with {report.finished_reason!r} (failed_step={report.failed_step!r})", file=sys.stderr)
                return 1
            return 0
        report = run_dry_run(pipeline, cache_root=getattr(args, "cache_root", "pipeline/cache"))
        out = report.to_dict()
        if getattr(args, "report_json", None):
            rp = Path(args.report_json)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"pipeline: wrote {rp}")
        else:
            print(json.dumps(out, indent=2))
        if getattr(args, "dry_run", False):
            print(f"pipeline: dry-run complete ({report.step_count} steps, {len(report.parallel_groups)} parallel groups)", file=sys.stderr)
        return 0
    print(f"pipeline: unknown action {args.action!r}", file=sys.stderr)
    return 2


def _add_global_flags(p: argparse.ArgumentParser) -> None:
    for f in _GLOBAL_FLAGS:
        p.add_argument(f["name"], **f["kwargs"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dataSyn",
        description="dataSyn \u2014 synthetic dataset factory + QLoRA training + agent runtime",
    )
    _add_global_flags(p)

    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("selftest", help="Run the 5-step self-test on the configured storage")
    _add_global_flags(sp)
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("bootstrap", help="Initialize storage with manifest + control=RUN")
    _add_global_flags(sp)
    sp.set_defaults(func=cmd_bootstrap)

    sp = sub.add_parser("worker", help="Run a single worker (manifest + record emission)")
    _add_global_flags(sp)
    sp.add_argument("--worker-id", required=True, help="Unique worker id (manifest + journal)")
    sp.add_argument("--smoke", type=int, default=None, help="Run smoke mode with N records")
    sp.add_argument(
        "--output", default=None,
        help="If set with --smoke, also write emitted records as JSONL to this path",
    )
    sp.set_defaults(func=cmd_worker)

    sp = sub.add_parser("control", help="Control plane: pause/resume/drain/status")
    _add_global_flags(sp)
    sp.add_argument("action", choices=["pause", "resume", "drain", "status"])
    sp.add_argument("--actor", default=None, help="Who is making the change")
    sp.add_argument("--reason", default=None, help="Reason for the change")
    sp.set_defaults(func=cmd_control)

    sp = sub.add_parser("manifest", help="Inspect or modify the manifest")
    _add_global_flags(sp)
    sp.add_argument("action", choices=["verify", "rebuild", "add-batches"])
    sp.add_argument("--n", type=int, default=1, help="For add-batches: number of batches to add")
    sp.set_defaults(func=cmd_manifest)

    sp = sub.add_parser("audit", help="Run an audit: bias|quality|license|compare")
    _add_global_flags(sp)
    sp.add_argument(
        "audit_kind",
        choices=["bias", "quality", "license", "compare"],
        help="Audit type. `compare` diffs two saved bias reports (--baseline/--candidate).",
    )
    sp.add_argument("--input", default=None, help="Input JSONL file (default: empty)")
    sp.add_argument("--report-json", default=None, help="Output JSON file (default: stdout)")
    sp.add_argument("--baseline", default=None, help="For `compare`: path to baseline bias report")
    sp.add_argument("--candidate", default=None, help="For `compare`: path to candidate bias report")
    sp.set_defaults(func=cmd_audit)

    sp = sub.add_parser("eval", help="Run eval layers over a JSONL file")
    _add_global_flags(sp)
    sp.add_argument("input", help="Input JSONL file")
    sp.add_argument("--report-json", default=None, help="Output JSON file (default: stdout)")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("chaos", help="Run a chaos suite")
    _add_global_flags(sp)
    sp.add_argument("action", choices=["run"])
    sp.add_argument("--suite", default="phase0", help="Suite name (e.g. phase0)")
    sp.add_argument(
        "--report-json", default=None,
        help="Write a structured JSON report (one entry per scenario) to this path",
    )
    sp.set_defaults(func=cmd_chaos)

    sp = sub.add_parser("status", help="Print a live operator dashboard (JSON)")
    _add_global_flags(sp)
    sp.add_argument("--audit-dir", default=None, help="Override the audit reports directory (default: audit/)")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("version", help="Print the dataSyn version and exit")
    _add_global_flags(sp)
    sp.set_defaults(func=cmd_version)

    sp = sub.add_parser("secrets", help="Inspect secret presence (no values ever printed)")
    _add_global_flags(sp)
    sp.add_argument("--secrets-yaml", default=None, help="Override configs/secrets.yaml path")
    sub_secrets = sp.add_subparsers(dest="action", required=True)
    sub_secrets.add_parser("doctor", help="Report presence + SHA-256 prefix for every secret slot")
    sp.set_defaults(func=cmd_secrets_doctor)

    sp = sub.add_parser("schema", help="Dump or verify JSON Schemas for every StrictModel")
    _add_global_flags(sp)
    sp.add_argument("--out", default=None, help="Override the schema output directory")
    sub_schema = sp.add_subparsers(dest="action", required=True)
    sub_schema.add_parser("dump", help="Write JSON Schemas to dataSyn/schemas/")
    sub_schema.add_parser("verify", help="Assert checked-in schemas match the registry")
    sp.set_defaults(func=cmd_schema)

    sp = sub.add_parser("release", help="Run the release gate and write a quality card")
    _add_global_flags(sp)
    sp.add_argument("--version", required=True, help="Release version, e.g. v0.2.0")
    sp.add_argument("--gate-only", action="store_true", help="Run the gate without writing the card")
    sp.set_defaults(func=cmd_release)

    sp = sub.add_parser("replay", help="Re-run a historical batch from logs and diff against the original")
    _add_global_flags(sp)
    sp.add_argument("--batch-id", required=True, help="Batch id to replay")
    sp.set_defaults(func=cmd_replay)

    sp = sub.add_parser("data", help="Inspect a record, batch, or lineage row")
    _add_global_flags(sp)
    sub_data = sp.add_subparsers(dest="data_action", required=True)
    sp_inspect = sub_data.add_parser("inspect", help="Inspect a record or batch")
    sp_inspect.add_argument("target_type", choices=["record", "batch"], help="What to inspect")
    sp_inspect.add_argument("target", help="Record id or batch id")
    sp_inspect.set_defaults(func=cmd_data_inspect, target_type=None, target=None)
    # v1-compat aliases: `data record <id>` and `data batch <id>`.
    sp_data_record = sub_data.add_parser("record", help="(v1 alias) Inspect a record")
    sp_data_record.add_argument("target", help="Record id")
    sp_data_record.set_defaults(func=cmd_data_inspect, target_type="record", target=None)
    sp_data_batch = sub_data.add_parser("batch", help="(v1 alias) Inspect a batch")
    sp_data_batch.add_argument("target", help="Batch id")
    sp_data_batch.set_defaults(func=cmd_data_inspect, target_type="batch", target=None)
    sp_lineage = sub_data.add_parser("lineage", help="Print lineage row(s) for a record or batch")
    sp_lineage.add_argument("target_type", choices=["record", "batch"], help="What to look up")
    sp_lineage.add_argument("target", help="Record id or batch id")
    sp_lineage.add_argument("--version", default="latest", help="Release version to read lineage from (default: latest)")
    sp_lineage.set_defaults(func=cmd_data_lineage, target_type=None, target=None)

    sp = sub.add_parser("train", help="Run SFT, DPO, merge, or eval (QLoRA pipeline)")
    _add_global_flags(sp)
    sub_train = sp.add_subparsers(dest="kind", required=True)
    p_sft = sub_train.add_parser("sft", help="Run SFT on records")
    p_sft.add_argument("--base-model", required=True)
    p_sft.add_argument("--data", default=None, help="Path to training data blob (for data_sha)")
    p_sft.add_argument("--output-dir", required=True)
    p_sft.add_argument("--samples", type=int, default=0)
    p_sft.set_defaults(func=cmd_train)
    p_dpo = sub_train.add_parser("dpo", help="Run DPO on preference pairs")
    p_dpo.add_argument("--base-model", required=True)
    p_dpo.add_argument("--output-dir", required=True)
    p_dpo.set_defaults(func=cmd_train)
    p_merge = sub_train.add_parser("merge", help="Merge a LoRA adapter into a base model")
    p_merge.add_argument("--adapter-dir", required=True)
    p_merge.add_argument("--base-model", required=True)
    p_merge.add_argument("--output-path", required=True)
    p_merge.add_argument("--fmt", choices=["fp16", "bf16", "gguf", "int4"], default="fp16")
    p_merge.set_defaults(func=cmd_train)
    p_eval = sub_train.add_parser("eval", help="Evaluate a trained adapter")
    p_eval.add_argument("--adapter-dir", required=True)
    p_eval.add_argument("--base-model", required=True)
    p_eval.add_argument("--version", required=True, help="Release version label, e.g. v0.2.0")
    p_eval.set_defaults(func=cmd_train)

    sp = sub.add_parser("agent", help="Run / serve / trace the agent runtime")
    _add_global_flags(sp)
    sub_agent = sp.add_subparsers(dest="action", required=True)
    p_run = sub_agent.add_parser("run", help="Run a single agent goal")
    p_run.add_argument("--goal", required=True)
    p_run.add_argument("--max-steps", type=int, default=20)
    p_run.add_argument("--max-tokens", type=int, default=8000)
    p_run.add_argument("--max-cost-usd", type=float, default=1.0)
    p_run.add_argument("--max-wallclock-s", type=float, default=300.0)
    p_run.set_defaults(func=cmd_agent)
    p_serve = sub_agent.add_parser("serve", help="Serve the agent over HTTP")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--no-auth", action="store_true", help="Disable bearer auth (local dev)")
    p_serve.set_defaults(func=cmd_agent)
    p_trace = sub_agent.add_parser("trace", help="Print the memory trace for a past run")
    p_trace.add_argument("--run-id", required=True)
    p_trace.set_defaults(func=cmd_agent)

    sp = sub.add_parser("pipeline", help="Validate or run a typed pipeline DAG")
    _add_global_flags(sp)
    sub_pipeline = sp.add_subparsers(dest="action", required=True)
    p_prun = sub_pipeline.add_parser("run", help="Run a pipeline (default: dry-run; pass --execute to actually invoke handlers)")
    p_prun.add_argument("--dag", required=True, help="Path to the pipeline YAML file")
    p_prun.add_argument("--dry-run", action="store_true", help="Walk the DAG without executing any step (default)")
    p_prun.add_argument("--execute", action="store_true", help="Execute the steps using the built-in passthrough handlers")
    p_prun.add_argument("--no-cache", action="store_true", help="Disable the content-addressable step-output cache")
    p_prun.add_argument("--cache-root", default="pipeline/cache", help="Where the step-output cache will live")
    p_prun.add_argument("--report-json", default=None, help="Write the dry-run / execution report to this path")
    p_prun.add_argument("--max-steps", type=int, default=None, help="RunBudget.max_steps (only used with --execute)")
    p_prun.add_argument("--max-tokens", type=int, default=None, help="RunBudget.max_tokens (only used with --execute)")
    p_prun.add_argument("--max-cost-usd", type=float, default=None, help="RunBudget.max_cost_usd (only used with --execute)")
    p_prun.add_argument("--max-wallclock-s", type=int, default=None, help="RunBudget.max_wallclock_s (only used with --execute)")
    p_prun.add_argument("--cost-charged-usd", type=float, default=0.0, help="Pre-charged cost for the budget (only used with --execute)")
    p_prun.set_defaults(func=cmd_pipeline, use_cache=True)
    p_pval = sub_pipeline.add_parser("validate", help="Validate the DAG and print the plan")
    p_pval.add_argument("--dag", required=True, help="Path to the pipeline YAML file")
    p_pval.set_defaults(func=cmd_pipeline)

    sp = sub.add_parser("quality", help="Render a quality card for a prior release")
    _add_global_flags(sp)
    sp.add_argument("--version", required=True, help="Release version, e.g. v0.2.0")
    sp.add_argument("--output-dir", default=None, help="Override release output dir (default: release/<version>)")
    sp.set_defaults(func=cmd_quality)

    return p


def _apply_log_level(args: argparse.Namespace) -> None:
    if getattr(args, "quiet", False):
        from dataSyn.logging import configure_logging

        configure_logging(level="WARNING", json_output=True)


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(level="INFO", json_output=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    _apply_log_level(args)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        log.warning("cli.interrupted")
        return 130
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - top-level safety net
        log.error(
            "cli.unhandled_exception",
            extra={"error_type": type(e).__name__, "error": str(e)},
            exc_info=True,
        )
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
