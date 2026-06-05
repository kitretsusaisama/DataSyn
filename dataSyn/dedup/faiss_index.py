from __future__ import annotations

from dataSyn.errors import FatalError


class FaissIndex:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise FatalError("FAISS index is loaded in Phase 1.")
