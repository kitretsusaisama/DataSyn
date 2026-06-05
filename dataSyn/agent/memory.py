from __future__ import annotations

from dataSyn.errors import FatalError


class Memory:
    def get(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("Agent memory is implemented in Phase 5.")
    def put(self, *_args: object, **_kwargs: object) -> None:
        raise FatalError("Agent memory is implemented in Phase 5.")
