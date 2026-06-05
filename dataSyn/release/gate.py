from __future__ import annotations

from dataSyn.errors import FatalError


def run_gate(*_args: object, **_kwargs: object) -> bool:
    raise FatalError("Release gate is implemented in Phase 6.")
