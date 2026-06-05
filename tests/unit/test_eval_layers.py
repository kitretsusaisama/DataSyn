"""Unit tests for dataSyn.eval.layers (L1+L2)."""

from __future__ import annotations

import pytest

from dataSyn.eval.layers import DedupIndex, l1_syntactic, l2_dedup, run_layers

pytestmark = pytest.mark.unit


def _cot(answer: str, idx: int = 0) -> dict:
    return {
        "id": f"cot_{idx:016x}",
        "type": "cot",
        "category": "math",
        "domain": "arith",
        "difficulty": "easy",
        "question": "1+1",
        "reasoning": "step by step derivation: one plus one equals two in base ten",
        "answer": answer,
        "source_models": ["m1"],
        "prompt_template_id": "t1",
        "prompt_seed": 0,
        "license_flags": ["apache-2.0"],
        "degraded": False,
        "created_at": "2026-06-01T00:00:00Z",
        "generator_version": "0.1.0",
    }


def test_l1_passes_valid_record() -> None:
    assert l1_syntactic(_cot("the answer is two — one plus one equals two")).ok


def test_l1_fails_missing_field() -> None:
    r = dict(_cot("the answer is two — one plus one equals two"))
    del r["answer"]
    assert not l1_syntactic(r).ok


def test_l2_first_sight_accepted() -> None:
    idx = DedupIndex()
    res = l2_dedup(_cot("the answer is two — one plus one equals two", idx=1), idx)
    assert res.ok
    assert res.score is not None


def test_l2_detects_near_duplicate() -> None:
    idx = DedupIndex(threshold=0.5)
    l2_dedup(_cot("the capital of france is paris — ville lumière", idx=1), idx)
    res = l2_dedup(_cot("the capital of france is paris — city of light", idx=2), idx)
    # The two are very similar, cosine on bag-of-words should be > 0.5.
    assert not res.ok
    assert res.extra.get("duplicate_of") is not None


def test_l2_different_texts_accepted() -> None:
    idx = DedupIndex()
    l2_dedup(_cot("two plus two is four in arithmetic operations", idx=1), idx)
    res = l2_dedup(_cot("kubernetes orchestrates containers across nodes", idx=2), idx)
    assert res.ok


def test_l2_threshold_validation() -> None:
    with pytest.raises(ValueError):
        DedupIndex(threshold=0.0)
    with pytest.raises(ValueError):
        DedupIndex(threshold=1.5)


def test_run_layers_short_circuits_on_failure() -> None:
    idx = DedupIndex()
    bad = _cot("the answer is two — one plus one equals two")
    del bad["answer"]
    results = run_layers(bad, idx)
    assert not results[0].ok
    # Should have stopped after L1 failure.
    assert len(results) == 1


def test_run_layers_passes_both_when_valid_and_unique() -> None:
    idx = DedupIndex()
    results = run_layers(
        _cot("a unique answer about kubernetes networking internals", idx=1), idx
    )
    assert all(r.ok for r in results)
