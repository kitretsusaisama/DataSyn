"""Quality card renderer.

``render(*, gate_verdict, eval_card, audit_reports, output_dir) -> Path``
writes both ``quality_card.md`` (human) and ``quality_card.json`` (machine)
to ``output_dir``.

The Markdown sections match the production plan: Summary, Eval, Bias,
License, Dedup, Reproducibility, Provenance, Cost. The JSON is the
machine-readable mirror.
"""
from __future__ import annotations

import json
import os
from typing import Any

from dataSyn.logging import get_logger
from dataSyn.models_schemas import GateVerdict

log = get_logger("release.card_renderer")


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body}\n"


def _summary(verdict: GateVerdict) -> str:
    status = "PASS" if verdict.ok else "BLOCK"
    blockers = "\n".join(f"- **{b.check}** ({b.severity}): {b.message}" for b in verdict.blockers) or "none"
    return f"**{status}** -- version `{verdict.version}` decided at `{verdict.decided_at}`\n\n**Blockers:**\n{blockers}\n"


def _eval_section(eval_card: dict[str, Any] | None) -> str:
    if not eval_card:
        return "_no eval card provided_\n"
    lines = [f"- {k}: {v}" for k, v in eval_card.get("per_benchmark", {}).items()]
    lifts = [f"- {k}: {v:+.3f}" for k, v in eval_card.get("lift_vs_base", {}).items()]
    return "**Per-benchmark scores:**\n" + "\n".join(lines) + "\n\n**Lift vs base:**\n" + "\n".join(lifts) + "\n"


def _bias_section(audit: dict[str, Any] | None) -> str:
    if not audit:
        return "_no bias report provided_\n"
    return json.dumps(audit, indent=2, sort_keys=True) + "\n"


def _license_section(audit: dict[str, Any] | None) -> str:
    if not audit:
        return "_no license report provided_\n"
    return json.dumps(audit, indent=2, sort_keys=True) + "\n"


def _dedup_section(dedup: dict[str, Any] | None) -> str:
    if not dedup:
        return "_no dedup report provided_\n"
    return json.dumps(dedup, indent=2, sort_keys=True) + "\n"


def _reproducibility_section(replay: dict[str, Any] | None) -> str:
    if not replay:
        return "_no replay report provided_\n"
    return json.dumps(replay, indent=2, sort_keys=True) + "\n"


def _provenance_section(prov: dict[str, Any] | None) -> str:
    if not prov:
        return "_no provenance report provided_\n"
    return json.dumps(prov, indent=2, sort_keys=True) + "\n"


def _cost_section(cost: dict[str, Any] | None) -> str:
    if not cost:
        return "_no cost report provided_\n"
    return json.dumps(cost, indent=2, sort_keys=True) + "\n"


def render(
    *,
    gate_verdict: GateVerdict,
    eval_card: dict[str, Any] | None = None,
    audit_reports: dict[str, Any] | None = None,
    dedup_report: dict[str, Any] | None = None,
    replay_report: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    cost: dict[str, Any] | None = None,
    output_dir: str = "release",
) -> str:
    """Write the quality card. Returns the path to the Markdown file."""
    os.makedirs(output_dir, exist_ok=True)
    md_parts = [
        f"# dataSyn quality card -- {gate_verdict.version}",
        _section("Summary", _summary(gate_verdict)),
        _section("Eval", _eval_section(eval_card)),
        _section("Bias", _bias_section((audit_reports or {}).get("bias"))),
        _section("License", _license_section((audit_reports or {}).get("license"))),
        _section("Dedup", _dedup_section(dedup_report)),
        _section("Reproducibility", _reproducibility_section(replay_report)),
        _section("Provenance", _provenance_section(provenance)),
        _section("Cost", _cost_section(cost)),
    ]
    md = "".join(md_parts)
    md_path = os.path.join(output_dir, "quality_card.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    js = {
        "version": gate_verdict.version,
        "ok": gate_verdict.ok,
        "decided_at": gate_verdict.decided_at,
        "checks": [c.model_dump() for c in gate_verdict.checks],
        "blockers": [b.model_dump() for b in gate_verdict.blockers],
        "eval": eval_card,
        "audit": audit_reports,
        "dedup": dedup_report,
        "replay": replay_report,
        "provenance": provenance,
        "cost": cost,
    }
    json_path = os.path.join(output_dir, "quality_card.json")
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(js, indent=2, sort_keys=True, default=str))
    log.info("release.card.written", extra={"path": md_path, "json_path": json_path, "ok": gate_verdict.ok})
    return md_path


__all__ = ["render"]
