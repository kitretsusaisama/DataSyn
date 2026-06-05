from __future__ import annotations

from dataSyn.errors import FatalError


class Embedder:
    def encode(self, _texts: list[str], *_args: object, **_kwargs: object) -> list[list[float]]:
        raise FatalError("Real embedder (sentence-transformers) is loaded in Phase 1.")
