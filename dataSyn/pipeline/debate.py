from __future__ import annotations

from dataSyn.errors import FatalError


def run_debate(*_args: object, **_kwargs: object) -> dict[str, str]:
    raise FatalError("Two-agent debate is implemented in Phase 2.")
