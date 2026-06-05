"""Unit tests for dataSyn.validate (L1 syntactic validation)."""

from __future__ import annotations

import pytest

from dataSyn.validate.rules import (
    RuleConfig,
    has_excessive_repetition,
    is_placeholder,
    validate_text,
)
from dataSyn.validate.run import validate_record

pytestmark = pytest.mark.unit


def test_cot_record_validates() -> None:
    rec = {
        "id": "cot_aaaa", "type": "cot", "category": "math", "domain": "arith",
        "difficulty": "easy", "question": "1+1", "reasoning": "step by step derivation",
        "answer": "the answer is two — one plus one equals two in base ten",
        "source_models": ["m1"], "prompt_template_id": "t1",
        "prompt_seed": 0, "license_flags": ["apache-2.0"], "degraded": False,
        "created_at": "2026-06-01T00:00:00Z", "generator_version": "0.1.0",
    }
    assert validate_record(rec).ok


def test_missing_required_field_fails() -> None:
    rec = {
        "id": "cot_aaaa", "type": "cot", "category": "math", "domain": "arith",
        "difficulty": "easy", "question": "1+1", "answer": "two",
        "source_models": ["m1"], "prompt_template_id": "t1", "prompt_seed": 0,
        "license_flags": ["apache-2.0"], "degraded": False,
        "created_at": "2026-06-01T00:00:00Z", "generator_version": "0.1.0",
    }
    res = validate_record(rec)
    assert not res.ok
    assert any("reasoning" in r for r in res.reasons)


def test_unknown_type_raises_schema_error() -> None:
    rec = {"type": "unknown"}
    with pytest.raises(Exception):
        validate_record(rec)


def test_too_short_answer_fails() -> None:
    cfg = RuleConfig(min_answer_chars=20)
    ok, reason = validate_text("short", config=cfg)
    assert not ok
    assert "too short" in reason


def test_placeholder_rejected() -> None:
    cfg = RuleConfig()
    ok, reason = validate_text("lorem ipsum dolor sit amet", config=cfg)
    assert not ok
    assert "placeholder" in reason.lower() or "placeholder" in reason


def test_excessive_repetition_detected() -> None:
    text = "foo bar " * 20
    assert has_excessive_repetition(text, n=2)


def test_clean_text_passes() -> None:
    cfg = RuleConfig()
    ok, reason = validate_text(
        "The capital of France is Paris. Paris has been the capital since the 10th century.",
        config=cfg,
    )
    assert ok, reason


def test_non_printable_rejected() -> None:
    cfg = RuleConfig()
    ok, _ = validate_text("hello\x00world", config=cfg)
    assert not ok


def test_is_placeholder_helper() -> None:
    assert is_placeholder("I don't know the answer")
    assert is_placeholder("as an AI, I cannot help with that")
    assert not is_placeholder("The answer is 42.")


def test_sft_record_validates() -> None:
    rec = {
        "id": "sft_aaaa", "type": "sft", "category": "code", "domain": "py",
        "difficulty": "easy", "instruction": "write hello world",
        "output": "print('hello world')", "source_models": ["m1"],
        "prompt_template_id": "t1", "prompt_seed": 0, "license_flags": ["mit"],
        "degraded": False, "created_at": "2026-06-01T00:00:00Z", "generator_version": "0.1.0",
    }
    assert validate_record(rec).ok
