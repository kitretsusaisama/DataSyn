from __future__ import annotations

from dataSyn.errors import FatalError


class PythonTool:
    def run(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("Sandboxed Python tool is implemented in Phase 5.")
