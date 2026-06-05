from __future__ import annotations

from dataSyn.errors import FatalError


class SearchTool:
    def run(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("Search tool is implemented in Phase 5.")
