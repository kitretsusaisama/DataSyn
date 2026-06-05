"""Quality audit. Trend analysis over time (called nightly)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from dataSyn.audit.bias import _answer_text, _is_refusal
from dataSyn.eval.layers import DedupIndex, l1_syntactic


@dataclass
class QualityReport:
    record_count: int = 0
    l1_pass_rate: float = 0.0
    l2_dup_rate: float = 0.0
    refusal_rate: float = 0.0
    by_layer: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_quality(records: Iterable[dict[str, Any]]) -> QualityReport:
    """Compute L1 pass rate, L2 dedup rate, and refusal rate over a batch of records."""
    recs = list(records)
    n = len(recs)
    if n == 0:
        return QualityReport()

    l1_pass = 0
    refusals = 0
    for r in recs:
        if l1_syntactic(r).ok:
            l1_pass += 1
        if _is_refusal(_answer_text(r)):
            refusals += 1

    index = DedupIndex()
    l2_dups = 0
    for r in recs:
        ans = _answer_text(r) or str(r.get("id", ""))
        rid = str(r.get("id", ""))
        is_new, _, _ = index.check(rid, ans)
        if not is_new:
            l2_dups += 1
        else:
            index.add(rid, ans)

    return QualityReport(
        record_count=n,
        l1_pass_rate=l1_pass / n,
        l2_dup_rate=l2_dups / n,
        refusal_rate=refusals / n,
        by_layer={"L1": l1_pass / n, "L2_unique": 1 - (l2_dups / n)},
    )


__all__ = ["QualityReport", "audit_quality"]
