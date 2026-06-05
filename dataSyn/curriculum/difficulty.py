from __future__ import annotations

from dataSyn.errors import FatalError


def label_difficulty(*_args: object, **_kwargs: object) -> str:
    raise FatalError("Difficulty labeler is implemented in Phase 3 (heuristic + LLM judge, κ > 0.4).")
