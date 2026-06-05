from __future__ import annotations

from dataSyn.errors import FatalError


def train_sft(*_args: object, **_kwargs: object) -> str:
    raise FatalError("QLoRA SFT is implemented in Phase 4.")
