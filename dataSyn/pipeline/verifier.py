from __future__ import annotations

from dataSyn.errors import FatalError


def verify_answer(*_args: object, **_kwargs: object) -> dict[str, object]:
    raise FatalError("Verifier is implemented in Phase 1.")
