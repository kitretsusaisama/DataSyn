from __future__ import annotations

from dataSyn.errors import FatalError


def create_app(*_args: object, **_kwargs: object) -> object:
    raise FatalError("Agent FastAPI app is implemented in Phase 5.")
