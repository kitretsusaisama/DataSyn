"""Retry decorators that respect the dataSyn error taxonomy."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from dataSyn.errors import CircuitOpenError, QuotaError, TransientError

T = TypeVar("T")


def retry_transient(fn: Callable[[], T], *, max_attempts: int = 5) -> T:
    """Retry transient errors with exponential backoff + jitter."""
    r = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=0.5, max=30) + wait_random(0, 1),
        retry=retry_if_exception_type((TransientError, QuotaError, CircuitOpenError)),
        reraise=True,
    )
    return r(fn)
