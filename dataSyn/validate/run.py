"""Validation runner. Composes schema + rules into the L1 evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field

from dataSyn.errors import SchemaError
from dataSyn.validate.rules import RuleConfig, validate_text
from dataSyn.validate.schemas import get_schema


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "reasons": list(self.reasons)}


def _check_required_schema(record: dict[str, object]) -> list[str]:
    """Cheap required-fields check; deeper validation is the L1 schema pass."""
    reasons: list[str] = []
    rec_type = record.get("type")
    if not isinstance(rec_type, str):
        return ["type: missing or not a string"]
    try:
        schema = get_schema(rec_type)
    except KeyError as e:
        raise SchemaError(str(e)) from e
    for key in schema.get("required", []):
        if key not in record:
            reasons.append(f"missing required field: {key}")
    return reasons


def validate_record(
    record: dict[str, object],
    *,
    rules: RuleConfig | None = None,
) -> ValidationResult:
    """Run L1 (syntactic) validation. Pure function; no I/O."""
    cfg = rules or RuleConfig()
    reasons = _check_required_schema(record)
    if reasons:
        return ValidationResult(ok=False, reasons=reasons)

    rec_type = record.get("type")
    answer_fields: list[str] = []
    if rec_type == "cot":
        answer_fields = ["answer", "reasoning"]
    elif rec_type == "sft":
        answer_fields = ["output"]
    elif rec_type == "critique":
        answer_fields = ["answer", "critique", "improved_answer"]
    elif rec_type == "debate":
        answer_fields = ["agent_a", "agent_b", "judge_decision"]
    elif rec_type == "tool":
        answer_fields = ["final_answer"]
    elif rec_type == "code":
        answer_fields = ["solution"]

    for f in answer_fields:
        v = record.get(f)
        if isinstance(v, str):
            ok, reason = validate_text(v, config=cfg, role=f)
            if not ok:
                reasons.append(reason)

    return ValidationResult(ok=not reasons, reasons=reasons)
