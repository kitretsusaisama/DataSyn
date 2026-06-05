from __future__ import annotations

from dataSyn.errors import FatalError


class HttpTool:
    def run(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("HTTP tool is implemented in Phase 5 (default-deny, allow-list).")
