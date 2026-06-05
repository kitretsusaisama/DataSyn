"""Inference interface. Phase 0+ stub; real inference in Phase 1."""

from __future__ import annotations

from dataSyn.errors import FatalError


def generate(*_args: object, **_kwargs: object) -> str:
    raise FatalError("Model inference is implemented in Phase 1.")
