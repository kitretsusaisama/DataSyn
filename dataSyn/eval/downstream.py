"""Downstream eval stub. Real implementation in Phase 4 (uses lm-evaluation-harness)."""

from __future__ import annotations

from typing import Any


def run_benchmarks(
    _model_path: str, *_args: Any, **_kwargs: Any
) -> dict[str, float]:
    """Run GSM8K, MATH, HumanEval, and the custom DevOps held-out set.

    Returns a dict {benchmark: score}. Implemented in Phase 4.
    """
    raise NotImplementedError(
        "run_benchmarks is implemented in Phase 4; uses lm-evaluation-harness + custom harness."
    )
