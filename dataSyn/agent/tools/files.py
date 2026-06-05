from __future__ import annotations

from dataSyn.errors import FatalError


class FilesTool:
    def run(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("Files tool is implemented in Phase 5.")
