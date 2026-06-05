from __future__ import annotations

from dataSyn.errors import FatalError


def answer_with_models(*_args: object, **_kwargs: object) -> dict[str, str]:
    raise FatalError("Multi-model answer generation is implemented in Phase 1.")
