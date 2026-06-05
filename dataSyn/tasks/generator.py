"""Task generator. Stub for Phase 0+, implemented in Phase 1."""

from __future__ import annotations

from typing import Any


def generate_tasks(_n: int, *_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
    """Generate N tasks (category, domain, difficulty, prompt). Phase 1: real LLM expansion."""
    raise NotImplementedError(
        "Task generator lands in Phase 1 (single-worker MVP); Phase 0+ uses fixed smoke templates."
    )
