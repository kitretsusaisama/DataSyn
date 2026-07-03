"""Per-record difficulty scoring.

``difficulty_score(record) -> DifficultyLabel`` computes a per-record
``kappa`` (the production plan's ?) from three components:

- length_z: the answer's length z-score within a 200-record rolling window
  of the same category (longer is harder).
- critic_entropy: 1 - |0.5 - normalized_critic_score|, capped to [0, 1].
  Higher entropy means the critic was more uncertain.
- cross_model_disagreement: 1 - mean pairwise Jaccard across the answer
  models (computed by ``eval.cross_model.cross_model_consistency``).

The label is a threshold on kappa: <0.3 easy, 0.3..0.7 medium, >0.7 hard.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Any

from dataSyn.models_schemas import DifficultyLabel


_WINDOW = 200


class _RollingLengths:
    """Per-category rolling window of answer lengths for the length z-score."""

    def __init__(self) -> None:
        self._windows: dict[str, deque[int]] = {}

    def update(self, category: str, length: int) -> None:
        dq = self._windows.setdefault(category, deque(maxlen=_WINDOW))
        dq.append(int(length))

    def z(self, category: str, length: int) -> float:
        dq = self._windows.get(category)
        if dq is None or len(dq) < 2:
            return 0.0
        mu = statistics.fmean(dq)
        sd = statistics.pstdev(dq) or 1.0
        return (float(length) - mu) / sd


_ROLLING = _RollingLengths()


def _length_component(record: dict[str, Any]) -> float:
    category = str(record.get("category", "default"))
    ans = str(record.get("answer", "") or record.get("output", "") or record.get("final_answer", ""))
    length = len(ans)
    z = _ROLLING.z(category, length)
    return max(0.0, min(1.0, 0.5 + 0.25 * z))


def _critic_component(record: dict[str, Any]) -> float:
    score = record.get("l3_score")
    if not isinstance(score, (int, float)):
        return 0.0
    norm = max(0.0, min(1.0, float(score) / 5.0))
    return max(0.0, min(1.0, 1.0 - abs(0.5 - norm)))


def _disagreement_component(record: dict[str, Any]) -> float:
    answers = record.get("source_answers")
    if not isinstance(answers, dict) or len(answers) < 2:
        return 0.0
    toks = [set(s.lower().split()) for s in answers.values() if isinstance(s, str)]
    if len(toks) < 2:
        return 0.0
    sims: list[float] = []
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            inter = len(toks[i] & toks[j])
            union = len(toks[i] | toks[j]) or 1
            sims.append(inter / union)
    if not sims:
        return 0.0
    return max(0.0, min(1.0, 1.0 - statistics.fmean(sims)))


def difficulty_score(record: dict[str, Any]) -> DifficultyLabel:
    """Compute the difficulty label for a record.

    Property-tested for monotonicity under answer-length growth and stability
    under deterministic re-runs.
    """
    ans = str(record.get("answer", "") or record.get("output", "") or record.get("final_answer", ""))
    category = str(record.get("category", "default"))
    _ROLLING.update(category, len(ans))
    c1 = _length_component(record)
    c2 = _critic_component(record)
    c3 = _disagreement_component(record)
    kappa = 0.4 * c1 + 0.3 * c2 + 0.3 * c3
    kappa = max(0.0, min(1.0, kappa))
    if kappa < 0.3:
        label = "easy"
    elif kappa < 0.7:
        label = "medium"
    else:
        label = "hard"
    return DifficultyLabel(
        kappa=float(kappa),
        label=label,
        components={"length_z": float(c1), "critic_entropy": float(c2), "disagreement": float(c3)},
    )


def reset_window() -> None:
    """Reset the rolling length window. Used by tests."""
    global _ROLLING
    _ROLLING = _RollingLengths()


__all__ = ["difficulty_score", "reset_window"]
