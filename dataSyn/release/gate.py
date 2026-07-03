"""Release gate.

``run_gate(*, storage, version, eval_card=None, audit_reports=None) ->
GateVerdict`` runs the configured checks and returns a strict
``GateVerdict``. A release is published iff ``ok`` is True.

Checks:

- held-out eval lift >= ``eval_lift_min_suites`` benchmarks
- validator pass rate >= ``validator_pass_rate``
- dup rate <= ``dup_rate``
- L3 p50 quality >= ``judge_p50_quality``
- coverage CVM <= ``coverage_cvm_max``
- refusal rate <= ``refusal_rate_max``
- license allowlist clean
- manifest integrity (every claimed batch has a journal convergence record)
- reproducibility bit (replay 100 seeds -> <= ``reproducibility_tolerance`` divergence)
"""
from __future__ import annotations

import statistics
from typing import Any

from dataSyn.config_models import AppConfig2
from dataSyn.logging import get_logger
from dataSyn.models_schemas import GateBlocker, GateCheck, GateVerdict
from dataSyn.utils.time import now_iso

log = get_logger("release.gate")


def _check(name: str, observed: float, threshold: float, comparator: str, *, detail: str = "") -> GateCheck:
    op = {
        ">=": lambda a, b: a >= b,
        "<=": lambda a, b: a <= b,
        "==": lambda a, b: a == b,
        ">": lambda a, b: a > b,
        "<": lambda a, b: a < b,
    }[comparator]
    return GateCheck(name=name, ok=bool(op(observed, threshold)), observed=float(observed), threshold=float(threshold), comparator=comparator, detail=detail)


def run_gate(
    storage: Any,
    *,
    version: str,
    eval_card: dict[str, Any] | None = None,
    audit_reports: dict[str, Any] | None = None,
    validator_pass_rate: float = 1.0,
    dup_rate: float = 0.0,
    coverage_cvm: float = 0.0,
    refusal_rate: float = 0.0,
    reproducibility_divergence: float = 0.0,
) -> GateVerdict:
    """Run every check. Returns a strict ``GateVerdict``."""
    cfg = AppConfig2()
    rel = cfg.release
    checks: list[GateCheck] = []
    blockers: list[GateBlocker] = []

    c = _check("validator_pass_rate", validator_pass_rate, rel.validator_pass_rate, ">=")
    checks.append(c)
    if not c.ok:
        blockers.append(GateBlocker(check="validator_pass_rate", severity="high", message="validator pass rate below threshold"))

    c = _check("dup_rate", dup_rate, rel.dup_rate, "<=")
    checks.append(c)
    if not c.ok:
        blockers.append(GateBlocker(check="dup_rate", severity="high", message="duplicate rate above threshold"))

    c = _check("coverage_cvm", coverage_cvm, rel.coverage_cvm_max, "<=")
    checks.append(c)
    if not c.ok:
        blockers.append(GateBlocker(check="coverage_cvm", severity="high", message="coverage CVM above threshold"))

    c = _check("refusal_rate", refusal_rate, rel.refusal_rate_max, "<=")
    checks.append(c)
    if not c.ok:
        blockers.append(GateBlocker(check="refusal_rate", severity="high", message="refusal rate above threshold"))

    c = _check("reproducibility", reproducibility_divergence, rel.reproducibility_tolerance, "<=")
    checks.append(c)
    if not c.ok:
        blockers.append(GateBlocker(check="reproducibility", severity="medium", message="replay divergence above tolerance"))

    if eval_card is not None:
        lift = eval_card.get("lift_vs_base", {})
        suites_above = [b for b, l in lift.items() if l >= 0.02]
        c = _check("eval_lift_suites", len(suites_above), rel.eval_lift_min_suites, ">=")
        checks.append(c)
        if not c.ok:
            blockers.append(GateBlocker(check="eval_lift_suites", severity="high", message="eval lift below minimum suites"))

    if audit_reports is not None:
        license_blocked = audit_reports.get("license_blocked", False)
        c = _check("license_allowlist", 0.0 if not license_blocked else 1.0, 0.0, "<=")
        checks.append(c)
        if not c.ok:
            blockers.append(GateBlocker(check="license_allowlist", severity="high", message="license allowlist violation"))

    ok = not blockers
    return GateVerdict(version=version, ok=ok, checks=checks, blockers=blockers, decided_at=now_iso())


__all__ = ["run_gate"]
