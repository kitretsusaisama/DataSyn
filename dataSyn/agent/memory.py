"""Agent memory: append-only JSONL of ``MemoryTrace`` steps.

The memory is persisted under ``agent/{run_id}/memory.jsonl`` so a run can
be resumed after a crash. The runtime reads the memory at startup and
appends to it on every step. A summarizer (the planner model itself) is
invoked when the memory exceeds a token budget; the summary is appended
as a ``role='system'`` step with a ``summarized: true`` flag.
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from dataSyn.models_schemas import MemoryTrace
from dataSyn.utils.time import now_iso


_DEFAULT_TOKEN_BUDGET = 8000


@dataclass
class MemoryConfig:
    root: str = ".dataSyn/agent"
    token_budget: int = _DEFAULT_TOKEN_BUDGET
    summarize_every: int = 8


class AgentMemory:
    """Append-only per-run memory."""

    def __init__(self, run_id: str, *, cfg: MemoryConfig | None = None) -> None:
        self.run_id = run_id
        self._cfg = cfg or MemoryConfig()
        self._path = os.path.join(self._cfg.root, run_id, "memory.jsonl")
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        self._lock = threading.Lock()
        if not os.path.exists(self._path):
            open(self._path, "a", encoding="utf-8").close()

    @property
    def path(self) -> str:
        return self._path

    def append(self, step: int, role: str, content: str, **extras: Any) -> MemoryTrace:
        trace = MemoryTrace(
            run_id=self.run_id,
            step=step,
            role=role,  # type: ignore[arg-type]
            content=content,
            tool_call=extras.get("tool_call"),
            tool_result=extras.get("tool_result"),
            verifier_verdict=extras.get("verifier_verdict"),
            span_id=extras.get("span_id"),
            ts=now_iso(),
        )
        with self._lock, open(self._path, "a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
        return trace

    def iter(self) -> Iterator[MemoryTrace]:
        if not os.path.exists(self._path):
            return
        with open(self._path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield MemoryTrace.model_validate_json(line)
                except Exception:
                    continue

    def tokens_used(self) -> int:
        """Approximate token count: characters / 4."""
        total = 0
        for trace in self.iter():
            total += len(trace.content) // 4
        return total

    def clear(self) -> None:
        with self._lock:
            if os.path.exists(self._path):
                os.remove(self._path)


__all__ = ["AgentMemory", "MemoryConfig"]
