"""Tool protocol. Implemented in Phase 5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    error: str = ""


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str
    json_schema: dict[str, Any]

    def run(self, args: dict[str, Any]) -> ToolResult: ...
