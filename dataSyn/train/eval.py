from __future__ import annotations

from dataSyn.errors import FatalError


def evaluate(*_args: object, **_kwargs: object) -> dict[str, float]:
    raise FatalError("Train-time eval is implemented in Phase 4.")
