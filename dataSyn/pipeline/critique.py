from __future__ import annotations

from dataSyn.errors import FatalError


def critique_answer(*_args: object, **_kwargs: object) -> dict[str, str]:
    raise FatalError("Self/cross critique is implemented in Phase 2.")
