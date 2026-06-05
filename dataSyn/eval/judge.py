"""LLM-as-judge stub. Real implementation in Phase 1."""

from __future__ import annotations

from typing import Any


def judge_quality(_record: dict[str, Any], *_args: Any, **_kwargs: Any) -> float:
    """Return a quality score 1.0-5.0 for a single record.

    Implemented in Phase 1 with a real judge model.
    """
    raise NotImplementedError(
        "judge_quality is implemented in Phase 1; uses the configured judge model."
    )
