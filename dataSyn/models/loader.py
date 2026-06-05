"""HF loader. Phase 0+ stub; real loader in Phase 1."""

from __future__ import annotations

from dataSyn.errors import FatalError


def load_model(*_args: object, **_kwargs: object) -> object:
    raise FatalError(
        "Model loader is implemented in Phase 1; Phase 0+ runs without a real model."
    )
