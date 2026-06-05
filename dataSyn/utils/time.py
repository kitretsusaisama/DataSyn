"""Time helpers. Monotonic for intervals, ISO-8601 UTC for timestamps."""

from __future__ import annotations

import time
from datetime import UTC, datetime


def now_iso() -> str:
    """ISO-8601 UTC timestamp with 'Z' suffix, e.g. '2026-06-05T12:34:56.789Z'."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def monotonic_s() -> float:
    return time.monotonic()
