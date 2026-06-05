"""Unit tests for dataSyn.circuit (circuit breaker)."""

from __future__ import annotations

import threading
import time

import pytest

from dataSyn.circuit import CircuitBreaker, CircuitConfig, CircuitState, get_breaker, reset_registry
from dataSyn.errors import CircuitOpenError

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_registry() -> None:
    reset_registry()


def _make(failure_threshold: int = 2, cooldown_s: float = 0.05) -> CircuitBreaker:
    return CircuitBreaker("t", CircuitConfig(failure_threshold=failure_threshold, success_threshold=1, cooldown_s=cooldown_s))


def test_closed_by_default() -> None:
    cb = _make()
    assert cb.state == CircuitState.CLOSED


def test_opens_after_threshold_failures() -> None:
    cb = _make()
    for _ in range(2):
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except RuntimeError:
            pass
    assert cb.state == CircuitState.OPEN


def test_open_rejects_calls() -> None:
    cb = _make()
    for _ in range(2):
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except RuntimeError:
            pass
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: "ok")


def test_half_open_then_closed_on_success() -> None:
    cb = _make()
    for _ in range(2):
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except RuntimeError:
            pass
    assert cb.state == CircuitState.OPEN
    time.sleep(0.06)
    result = cb.call(lambda: "ok")
    assert result == "ok"
    assert cb.state == CircuitState.CLOSED


def test_half_open_reopens_on_failure() -> None:
    cb = _make()
    for _ in range(2):
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        except RuntimeError:
            pass
    time.sleep(0.06)
    try:
        cb.call(lambda: (_ for _ in ()).throw(RuntimeError("still broken")))
    except RuntimeError:
        pass
    assert cb.state == CircuitState.OPEN


def test_force_open_and_close() -> None:
    cb = _make()
    cb.force_open()
    assert cb.state == CircuitState.OPEN
    cb.force_close()
    assert cb.state == CircuitState.CLOSED


def test_registry_returns_same_instance() -> None:
    a = get_breaker("x")
    b = get_breaker("x")
    assert a is b


def test_concurrent_failures_only_one_path_opens_circuit() -> None:
    cb = CircuitBreaker("t", CircuitConfig(failure_threshold=10, cooldown_s=0.05))
    barrier = threading.Barrier(8)

    def blow_up() -> None:
        barrier.wait()
        try:
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("x")))
        except RuntimeError:
            pass

    threads = [threading.Thread(target=blow_up) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # 8 failures, threshold 10 → still closed.
    assert cb.state == CircuitState.CLOSED
