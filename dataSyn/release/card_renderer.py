from __future__ import annotations

from dataSyn.errors import FatalError


def render(*_args: object, **_kwargs: object) -> None:
    raise FatalError("LICENSES.md renderer is implemented in Phase 6.")
