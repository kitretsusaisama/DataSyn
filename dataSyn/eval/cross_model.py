"""L4 evaluator: cross-model agreement.

Given a set of per-model answers to the same question, compute the
pairwise token-level Jaccard overlap and return the mean as the agreement
score 0..1. The score is 1.0 when the answers are byte-identical and
shrinks toward 0 as the answers diverge. Used by the curriculum module to
flag "hard" records where the models disagree.
"""
from __future__ import annotations

from typing import Any

from dataSyn.logging import get_logger

log = get_logger("eval.cross_model")


def cross_model_consistency(
    record: dict[str, Any],
    answers_by_model: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return an L4 ``EvalResult``-shaped dict.

    ``answers_by_model`` carries the same record's answers produced by each
    of the answer models. When not provided, the function falls back to
    ``record[\"source_answers\"]`` (set by the orchestrator) and otherwise
    returns ok=True with score=1.0 and the reason "single-model answer".
    """
    rid = str(record.get("id", "<unknown>"))
    pairs = answers_by_model or record.get("source_answers") or {}
    if not isinstance(pairs, dict) or len(pairs) < 2:
        return {
            "layer": "L4",
            "record_id": rid,
            "ok": True,
            "score": 1.0,
            "reasons": [],
            "extra": {"models": list(pairs.keys()) if isinstance(pairs, dict) else [], "single_model": True},
        }
    toks = [set(_tokenize(s)) for s in pairs.values() if isinstance(s, str)]
    if len(toks) < 2:
        return {
            "layer": "L4",
            "record_id": rid,
            "ok": True,
            "score": 1.0,
            "reasons": [],
            "extra": {"models": list(pairs.keys()), "single_model": True},
        }
    pairs_scores: list[float] = []
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            a, b = toks[i], toks[j]
            if not a and not b:
                continue
            inter = len(a & b)
            union = len(a | b) or 1
            pairs_scores.append(inter / union)
    score = sum(pairs_scores) / len(pairs_scores) if pairs_scores else 1.0
    return {
        "layer": "L4",
        "record_id": rid,
        "ok": score >= 0.5,
        "score": float(score),
        "reasons": [],
        "extra": {"models": list(pairs.keys()), "pair_count": len(pairs_scores)},
    }


def _tokenize(s: str) -> list[str]:
    return [t for t in s.lower().split() if t]


__all__ = ["cross_model_consistency"]
