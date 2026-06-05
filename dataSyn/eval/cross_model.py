"""Cross-model consistency stub. Real implementation in Phase 2."""

from __future__ import annotations

from typing import Any


def cross_model_consistency(_record: dict[str, Any], *_args: Any, **_kwargs: Any) -> float:
    """Return an agreement score 0.0-1.0 across N models on factual claims."""
    raise NotImplementedError(
        "cross_model_consistency is implemented in Phase 2; requires multi-model rollout."
    )
