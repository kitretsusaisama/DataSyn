"""Data quality card. Aggregates evaluator outputs into one summary."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class QualityCard:
    record_count: int = 0
    license_mix: dict[str, int] = field(default_factory=dict)
    validator_pass_rate: float = 0.0
    dup_rate: float = 0.0
    judge_p50_quality: float | None = None
    coverage_cvm: float | None = None
    refusal_rate: float = 0.0
    model_mix: dict[str, int] = field(default_factory=dict)
    category_mix: dict[str, int] = field(default_factory=dict)
    eval_results: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _is_refusal(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    needles = (
        "i cannot", "i can't", "i'm unable", "i am unable",
        "i don't know", "i do not know", "as an ai", "i'm just an ai",
    )
    return any(n in low for n in needles)


def build_quality_card(
    records: Iterable[dict[str, Any]],
    *,
    eval_results: list[dict[str, Any]] | None = None,
) -> QualityCard:
    recs = list(records)
    if not recs:
        return QualityCard()
    license_counter: Counter[str] = Counter()
    model_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    valid = 0
    refusals = 0
    for r in recs:
        for flag in r.get("license_flags", []) or []:
            license_counter[str(flag)] += 1
        for m in r.get("source_models", []) or []:
            model_counter[str(m)] += 1
        cat = str(r.get("category", ""))
        if cat:
            category_counter[cat] += 1
        rec_type = r.get("type", "")
        answer_text = ""
        if rec_type == "cot":
            answer_text = str(r.get("answer", ""))
        elif rec_type == "sft":
            answer_text = str(r.get("output", ""))
        elif rec_type == "critique":
            answer_text = str(r.get("improved_answer", ""))
        elif rec_type == "debate":
            answer_text = str(r.get("judge_decision", ""))
        elif rec_type == "tool":
            answer_text = str(r.get("final_answer", ""))
        elif rec_type == "code":
            answer_text = str(r.get("solution", ""))
        if answer_text and _is_refusal(answer_text):
            refusals += 1
        if r.get("_validated", True):
            valid += 1
    return QualityCard(
        record_count=len(recs),
        license_mix=dict(license_counter),
        validator_pass_rate=valid / len(recs) if recs else 0.0,
        dup_rate=0.0,
        refusal_rate=refusals / len(recs) if recs else 0.0,
        model_mix=dict(model_counter),
        category_mix=dict(category_counter),
        eval_results=list(eval_results or []),
    )
