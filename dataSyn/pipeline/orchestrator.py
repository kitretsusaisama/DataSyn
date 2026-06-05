from __future__ import annotations

from dataSyn.errors import FatalError


def orchestrate(*_args: object, **_kwargs: object) -> dict[str, object]:
    raise FatalError("Pipeline orchestrator is implemented in Phase 1.")
