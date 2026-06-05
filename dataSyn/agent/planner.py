from __future__ import annotations

from dataSyn.errors import FatalError


def plan(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
    raise FatalError("Agent planner is implemented in Phase 5.")
