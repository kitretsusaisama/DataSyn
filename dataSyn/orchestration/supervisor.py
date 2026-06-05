"""Multi-process supervisor (one runtime, N workers). Phase 2+."""

from __future__ import annotations

from dataSyn.errors import FatalError


def run_supervisor(*_args: object, **_kwargs: object) -> None:
    raise FatalError(
        "Supervisor (multi-process worker on a single runtime) is implemented in "
        "Phase 2 (multi-model + multi-worker). For Phase 0+, run `dataSyn worker` "
        "in N separate Colab notebooks with distinct --worker-id values."
    )
