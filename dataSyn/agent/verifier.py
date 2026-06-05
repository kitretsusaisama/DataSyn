from __future__ import annotations

from dataSyn.errors import FatalError


def verify(*_args: object, **_kwargs: object) -> bool:
    raise FatalError("Agent verifier is implemented in Phase 5.")
