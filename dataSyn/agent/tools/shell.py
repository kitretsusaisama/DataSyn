from __future__ import annotations

from dataSyn.errors import FatalError


class ShellTool:
    def run(self, *_args: object, **_kwargs: object) -> object:
        raise FatalError("Shell tool is implemented in Phase 5 (default-deny, allow-list).")
