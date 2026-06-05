from __future__ import annotations

from dataSyn.errors import FatalError


def run_dedup(*_args: object, **_kwargs: object) -> dict[str, int]:
    raise FatalError("Cluster-cap dedup sweep is implemented in Phase 3.")
