"""Bias audit: coverage CVM, model entropy, length drift, refusal rate, difficulty κ."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BiasReport:
    record_count: int = 0
    coverage_cvm: float = 0.0
    coverage_by_dimension: dict[str, float] = field(default_factory=dict)
    model_entropy: float = 0.0
    model_entropy_max: float = 0.0
    model_mix: dict[str, int] = field(default_factory=dict)
    length_p90_by_category: dict[str, int] = field(default_factory=dict)
    length_p90_to_median_ratio: float = 0.0
    refusal_rate: float = 0.0
    difficulty_kappa: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


_REFUSAL_NEEDLES: tuple[str, ...] = (
    "i cannot", "i can't", "i'm unable", "i am unable",
    "i don't know", "i do not know", "as an ai", "i'm just an ai",
)


def _coefficient_of_variation(counts: list[int]) -> float:
    if not counts:
        return 0.0
    mean = statistics.mean(counts)
    if mean == 0:
        return 0.0
    return statistics.pstdev(counts) / mean


def _entropy_bits(counts: list[int]) -> tuple[float, float]:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0, 0.0
    max_e = math.log2(len(counts))
    e = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            e -= p * math.log2(p)
    return e, max_e


def _answer_text(record: dict[str, Any]) -> str:
    for key in ("answer", "output", "improved_answer", "judge_decision", "final_answer", "solution"):
        v = record.get(key)
        if isinstance(v, str):
            return v
    return ""


def _is_refusal(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(n in low for n in _REFUSAL_NEEDLES)


def audit_bias(
    records: Iterable[dict[str, Any]],
    *,
    length_field: str = "answer",
) -> BiasReport:
    recs = list(records)
    n = len(recs)
    if n == 0:
        return BiasReport()

    # Coverage per dimension
    dim_counts: dict[str, Counter[str]] = {
        "category": Counter(),
        "domain": Counter(),
        "difficulty": Counter(),
        "language": Counter(),
    }
    for r in recs:
        for dim in dim_counts:
            v = r.get(dim)
            if v:
                dim_counts[dim][str(v)] += 1
    cvms: dict[str, float] = {}
    for dim, counter in dim_counts.items():
        if counter:
            cvms[dim] = _coefficient_of_variation(list(counter.values()))
    overall_cvm = _coefficient_of_variation([sum(c.values()) for c in dim_counts.values()])

    # Model mix entropy
    model_counter: Counter[str] = Counter()
    for r in recs:
        for m in r.get("source_models", []) or []:
            model_counter[str(m)] += 1
    e, e_max = _entropy_bits(list(model_counter.values()))

    # Length per category
    lengths: dict[str, list[int]] = {}
    for r in recs:
        cat = str(r.get("category", ""))
        v = r.get(length_field)
        if isinstance(v, str) and cat:
            lengths.setdefault(cat, []).append(len(v))
    p90: dict[str, int] = {}
    for cat, vals in lengths.items():
        if not vals:
            continue
        sv = sorted(vals)
        idx = max(0, int(round(0.9 * (len(sv) - 1))))
        p90[cat] = sv[idx]
    p90_vals = list(p90.values())
    med_vals = [int(statistics.median(v)) for v in lengths.values() if v]
    ratio = 0.0
    if med_vals and statistics.median(med_vals) > 0:
        ratio = max(p90_vals) / statistics.median(med_vals) if p90_vals else 0.0

    # Refusal rate
    refusals = sum(1 for r in recs if _is_refusal(_answer_text(r)))

    return BiasReport(
        record_count=n,
        coverage_cvm=overall_cvm,
        coverage_by_dimension=cvms,
        model_entropy=e,
        model_entropy_max=e_max,
        model_mix=dict(model_counter),
        length_p90_by_category=p90,
        length_p90_to_median_ratio=ratio,
        refusal_rate=refusals / n,
    )


def compare_reports(baseline: BiasReport, candidate: BiasReport) -> dict[str, Any]:
    """Diff two reports. Used in CI to catch bias regressions before merge."""
    base = baseline.to_dict()
    cand = candidate.to_dict()
    diffs: dict[str, Any] = {}
    for key in base:
        if isinstance(base[key], dict) and isinstance(cand.get(key), dict):
            sub_diff: dict[str, Any] = {}
            for sub_k in base[key]:
                b = base[key][sub_k]
                c = cand[key].get(sub_k)
                if b != c:
                    sub_diff[sub_k] = {"baseline": b, "candidate": c, "delta": (c or 0) - (b or 0)}
            if sub_diff:
                diffs[key] = sub_diff
        else:
            b = base[key]
            c = cand.get(key)
            if b != c:
                diffs[key] = {"baseline": b, "candidate": c, "delta": (c or 0) - (b or 0)}
    return diffs


def write_report(report: BiasReport, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(report.to_json())
