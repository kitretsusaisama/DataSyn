"""Circuit breaker. Per-downstream state machine (closed/half_open/open)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from dataSyn.errors import CircuitOpenError

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitConfig:
    failure_threshold: int = 5
    success_threshold: int = 2
    cooldown_s: float = 30.0
    half_open_max_concurrent: int = 1


class CircuitBreaker:
    def __init__(self, name: str, config: CircuitConfig | None = None) -> None:
        self.name = name
        self.config = config or CircuitConfig()
        self._state: CircuitState = CircuitState.CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at: float = 0.0
        self._lock = threading.Lock()
        self._half_open_in_flight = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_close()
            return self._state

    def _maybe_close(self) -> None:
        if self._state == CircuitState.OPEN and (
            time.monotonic() - self._opened_at
        ) >= self.config.cooldown_s:
            self._state = CircuitState.HALF_OPEN
            self._successes = 0
            self._half_open_in_flight = 0

    def call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            self._maybe_close()
            if self._state == CircuitState.OPEN:
                raise CircuitOpenError(f"circuit '{self.name}' is open")
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.config.half_open_max_concurrent:
                    raise CircuitOpenError(
                        f"circuit '{self.name}' is half-open at capacity"
                    )
                self._half_open_in_flight += 1
        try:
            result = fn()
        except Exception:
            self._on_failure()
            raise
        else:
            self._on_success()
            return result

    def _on_success(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._successes += 1
                if self._successes >= self.config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failures = 0
            else:
                self._failures = 0

    def _on_failure(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._failures += 1
            if (
                self._failures >= self.config.failure_threshold
                or self._state == CircuitState.HALF_OPEN
            ):
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._successes = 0

    def force_open(self) -> None:
        with self._lock:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()

    def force_close(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failures = 0
            self._successes = 0


_REGISTRY: dict[str, CircuitBreaker] = {}
_REGISTRY_LOCK = threading.Lock()


def get_breaker(name: str, config: CircuitConfig | None = None) -> CircuitBreaker:
    with _REGISTRY_LOCK:
        if name not in _REGISTRY:
            _REGISTRY[name] = CircuitBreaker(name, config)
        return _REGISTRY[name]


def reset_registry() -> None:
    with _REGISTRY_LOCK:
        _REGISTRY.clear()
