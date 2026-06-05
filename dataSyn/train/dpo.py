from __future__ import annotations

from dataSyn.errors import FatalError


def train_dpo(*_args: object, **_kwargs: object) -> str:
    raise FatalError("DPO is implemented in Phase 4.")
