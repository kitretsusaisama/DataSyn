"""dataSyn CLI. Entry point: `python -m dataSyn <subcommand> [args]`.

Subcommands (Phase 0+):
- selftest                Run the 5-step self-test on the configured storage.
- worker                  Run a single worker (manifest + record emission).
- control pause|resume|drain|status
- manifest verify|rebuild|add-batches N
- audit bias|quality|license
- eval layers             Run L1+L2 on a JSONL file.
- chaos run --suite NAME  Run a chaos suite (e.g. phase0).
- bootstrap               Initialize storage with manifest + control.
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


def _build_storage(args: argparse.Namespace) -> Any:
    """Resolve storage from --storage flag (overrides config)."""
    from dataSyn.storage.factory import build_storage
    cfg_path = getattr(args, "config", None) or "configs/default.yaml"
    cfg = load_config(cfg_path)
    if getattr(args, "storage", None):
        cfg["storage"] = {**cfg.get("storage", {}), "backend": args.storage}
    return build_storage(cfg)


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


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_selftest(args: argparse.Namespace) -> int:
    from dataSyn.selftest import all_ok, fail_summary, run_self_test
    storage = _build_storage(args)
    config_path = Path(args.config) if getattr(args, "config", None) else Path("configs/default.yaml")
    results = run_self_test(storage, config_path=config_path)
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
    from dataSyn.orchestration.worker import run_smoke, run_worker
    storage = _build_storage(args)
    if getattr(args, "smoke", None):
        result = run_smoke(storage, worker_id=args.worker_id, n_records=args.smoke)
    else:
        result = run_worker(storage, worker_id=args.worker_id)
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
            print(f"  {b.id} {b.state.value} owner={b.owner or '-'}")
    elif args.action == "rebuild":
        snap = m.initialize()
        print(f"manifest: rebuilt (idempotent) version={snap.version} batches={len(snap.batches)}")
    elif args.action == "add-batches":
        snap = m.add_batches(args.n)
        print(f"manifest: +{args.n} batches; now total={len(snap.batches)}")
    else:
        print(f"unknown manifest action: {args.action}", file=sys.stderr)
        return 2
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    audit_kind = args.audit_kind
    records = _read_jsonl(Path(args.input)) if getattr(args, "input", None) else []
    out_path = Path(args.report_json) if getattr(args, "report_json", None) else None

    if audit_kind == "bias":
        from dataSyn.audit.bias import audit_bias
        report: Any = audit_bias(records)
        text = report.to_json()
    elif audit_kind == "quality":
        from dataSyn.audit.quality import audit_quality
        report = audit_quality(records)
        text = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    elif audit_kind == "license":
        from dataSyn.audit.license import audit_license
        report = audit_license(records)
        text = json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
    else:
        print(f"unknown audit kind: {audit_kind}", file=sys.stderr)
        return 2

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"audit: wrote {out_path}")
    else:
        print(text)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from dataSyn.eval.layers import DedupIndex, l1_syntactic, l2_dedup
    records = _read_jsonl(Path(args.input))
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
        "input": args.input,
        "record_count": len(records),
        "l1_pass": pass_l1,
        "l2_dups": drop_l2,
        "l2_unique": len(records) - drop_l2,
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_chaos(args: argparse.Namespace) -> int:
    """Run a chaos suite. Phase 0+ uses the in-process chaos runner."""
    from dataSyn.chaos import run_suite
    rc = run_suite(args.suite)
    return rc


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dataSyn",
        description="dataSyn — synthetic dataset factory + QLoRA training + agent runtime",
    )
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--storage", default=None, help="Override storage backend: fake|drive|r2")

    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("selftest", help="Run the 5-step self-test on the configured storage")
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("bootstrap", help="Initialize storage with manifest + control=RUN")
    sp.set_defaults(func=cmd_bootstrap)

    sp = sub.add_parser("worker", help="Run a single worker (manifest + record emission)")
    sp.add_argument("--worker-id", required=True, help="Unique worker id (used in manifest + journal)")
    sp.add_argument("--smoke", type=int, default=None, help="Run smoke mode with N records")
    sp.set_defaults(func=cmd_worker)

    sp = sub.add_parser("control", help="Control plane: pause/resume/drain/status")
    sp.add_argument("action", choices=["pause", "resume", "drain", "status"])
    sp.add_argument("--actor", default=None, help="Who is making the change")
    sp.add_argument("--reason", default=None, help="Reason for the change")
    sp.set_defaults(func=cmd_control)

    sp = sub.add_parser("manifest", help="Inspect or modify the manifest")
    sp.add_argument("action", choices=["verify", "rebuild", "add-batches"])
    sp.add_argument("--n", type=int, default=1, help="For add-batches: number of batches to add")
    sp.set_defaults(func=cmd_manifest)

    sp = sub.add_parser("audit", help="Run an audit: bias|quality|license")
    sp.add_argument("audit_kind", choices=["bias", "quality", "license"])
    sp.add_argument("--input", default=None, help="Input JSONL file (default: empty)")
    sp.add_argument("--report-json", default=None, help="Output JSON file (default: stdout)")
    sp.set_defaults(func=cmd_audit)

    sp = sub.add_parser("eval", help="Run eval layers over a JSONL file")
    sp.add_argument("input", help="Input JSONL file")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("chaos", help="Run a chaos suite")
    sp.add_argument("action", choices=["run"])
    sp.add_argument("--suite", default="phase0", help="Suite name (e.g. phase0)")
    sp.set_defaults(func=cmd_chaos)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging(level="INFO", json_output=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        log.warning("cli.interrupted")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
