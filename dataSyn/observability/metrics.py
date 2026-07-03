"""Prometheus metrics. Graceful no-op when ``prometheus_client`` isn't installed.

Every counter, histogram, and gauge is declared at module import time. When
the library is present, values are real. When it is missing, the API still
exists and the calls succeed with zero overhead.

The metric names are stable: they are part of the production contract
consumed by the Grafana dashboards and alert rules.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server

    _HAVE_PROM = True
except ImportError:  # pragma: no cover - exercised by tests that mock the import
    _HAVE_PROM = False

    class _NoopMetric:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def labels(self, **_kwargs: Any) -> "_NoopMetric":
            return self

        def inc(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def dec(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def set(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def observe(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    Counter = Gauge = Histogram = _NoopMetric  # type: ignore[misc,assignment]

    def start_http_server(*_args: Any, **_kwargs: Any) -> None:  # type: ignore[no-redef]
        return None


# Counters -------------------------------------------------------------------

records_emitted_total = Counter(
    "datasyn_records_emitted_total",
    "Records successfully written to storage.",
    ["type", "model"],
)
records_rejected_total = Counter(
    "datasyn_records_rejected_total",
    "Records rejected by a validator or evaluator.",
    ["layer", "reason"],
)
circuit_state = Gauge(
    "datasyn_circuit_state",
    "Circuit breaker state (0=closed, 1=open, 2=half-open).",
    ["name"],
)
worker_uptime_seconds = Gauge(
    "datasyn_worker_uptime_seconds",
    "Worker uptime in seconds.",
)
chaos_injected_total = Counter(
    "datasyn_chaos_injected_total",
    "Chaos scenarios injected.",
    ["kind"],
)
cost_usd_total = Counter(
    "datasyn_cost_usd_total",
    "Cumulative USD cost per model.",
    ["model"],
)
dedup_index_size = Gauge(
    "datasyn_dedup_index_size",
    "Number of vectors in the dedup index.",
)
tokens_per_s = Gauge(
    "datasyn_tokens_per_s",
    "Throughput in tokens per second per model.",
    ["model"],
)
queue_depth = Gauge(
    "datasyn_queue_depth",
    "Queue depth at a pipeline stage.",
    ["stage"],
)
kv_cache_hit_ratio = Gauge(
    "datasyn_kv_cache_hit_ratio",
    "KV-cache hit ratio (0..1).",
)
prompt_cache_hit_ratio = Gauge(
    "datasyn_prompt_cache_hit_ratio",
    "Prompt cache hit ratio (0..1).",
)

# Histograms -----------------------------------------------------------------

generate_latency_seconds = Histogram(
    "datasyn_generate_latency_seconds",
    "Latency of a single ``models.inference.generate`` call.",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
)
journal_append_seconds = Histogram(
    "datasyn_journal_append_seconds",
    "Latency of a single ``LocalJournal.append`` call.",
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0),
)
storage_put_seconds = Histogram(
    "datasyn_storage_put_seconds",
    "Latency of a single ``Storage.put`` call.",
    ["backend"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
)


def start_metrics_server(port: int) -> None:
    """Start the Prometheus HTTP server on ``port``. No-op if the lib is missing."""
    if not _HAVE_PROM:
        return
    start_http_server(port)


@contextmanager
def time_generate(model: str) -> Iterator[None]:
    """Context manager: time a ``generate`` call and observe its histogram."""
    start = time.monotonic()
    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        try:  # pragma: no cover
            generate_latency_seconds.labels(model=model).observe(elapsed)
        except Exception:  # pragma: no cover
            pass


@contextmanager
def time_storage_put(backend: str) -> Iterator[None]:
    start = time.monotonic()
    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        try:  # pragma: no cover
            storage_put_seconds.labels(backend=backend).observe(elapsed)
        except Exception:  # pragma: no cover
            pass


@contextmanager
def time_journal_append() -> Iterator[None]:
    start = time.monotonic()
    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        try:  # pragma: no cover
            journal_append_seconds.observe(elapsed)
        except Exception:  # pragma: no cover
            pass


def observe_cost(model: str, usd: float) -> None:
    if usd <= 0:
        return
    try:
        cost_usd_total.labels(model=model).inc(usd)
    except Exception:
        pass


def is_prometheus_available() -> bool:
    return _HAVE_PROM


__all__ = [
    "circuit_state",
    "cost_usd_total",
    "dedup_index_size",
    "generate_latency_seconds",
    "is_prometheus_available",
    "journal_append_seconds",
    "kv_cache_hit_ratio",
    "observe_cost",
    "prompt_cache_hit_ratio",
    "queue_depth",
    "records_emitted_total",
    "records_rejected_total",
    "start_metrics_server",
    "storage_put_seconds",
    "time_generate",
    "time_journal_append",
    "time_storage_put",
    "tokens_per_s",
    "worker_uptime_seconds",
]
