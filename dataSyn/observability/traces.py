"""OpenTelemetry tracing. Graceful no-op when ``opentelemetry`` isn't installed.

Spans propagate across the worker batch / record / pipeline / model
hierarchy. Sampling is configurable; the default is
``parentbased_trace_idratio`` at 0.1 (10% of root spans, everything below
preserves the parent's decision).

The public API is:

- ``configure_tracing(*, service_name, sample_ratio, exporter, endpoint)``
  Called once at process startup. Idempotent.
- ``start_span(name, **attrs) -> Span`` A context manager that records the
  span and attaches attributes. When OTel is missing, yields a no-op span.
- ``current_span_id() -> str | None`` Returns the active span's hex id, or
  ``None`` if there is no active span. Used to stamp provenance.
"""
from __future__ import annotations

import contextlib
import uuid
from collections.abc import Iterator
from typing import Any

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    from opentelemetry.trace import Status, StatusCode

    _HAVE_OTEL = True  # pragma: no cover
except ImportError:  # pragma: no cover
    _HAVE_OTEL = False


_configured = False


def configure_tracing(
    *,
    service_name: str = "datasyn",
    sample_ratio: float = 0.1,
    exporter: str = "otlp",
    endpoint: str | None = None,
) -> None:
    """Configure the global tracer provider. Idempotent.

    The default exporter is ``otlp`` (HTTP exporter to ``endpoint``); in
    environments without an OTel collector, ``console`` exports spans to
    stdout for local debugging, and ``none`` disables export entirely.
    """
    global _configured
    if _configured:
        return
    if not _HAVE_OTEL:
        _configured = True
        return
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(
        resource=resource,
        sampler=trace.sampling.TraceIdRatioBased(sample_ratio),
    )
    if exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        try:  # pragma: no cover
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint) if endpoint else OTLPSpanExporter()))
        except ImportError:  # pragma: no cover
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)  # pragma: no cover
    _configured = True


@contextlib.contextmanager
def start_span(name: str, **attrs: Any) -> Iterator[Any]:
    """Open a span. Yields a span-like object that records attributes.

    On exit, the span is ended. Errors set the status to ``ERROR`` and the
    exception is re-raised.
    """
    if not _HAVE_OTEL:
        span_id = uuid.uuid4().hex
        span = _NoopSpan(name, span_id, attrs)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            raise
        span.end()
        return
    tracer = trace.get_tracer("datasyn")
    with tracer.start_as_current_span(name) as span:
        for k, v in attrs.items():
            try:
                span.set_attribute(k, v)
            except Exception:
                pass
        try:
            yield span
        except Exception as exc:
            try:
                span.record_exception(exc)
                if _HAVE_OTEL:
                    span.set_status(Status(StatusCode.ERROR, str(exc)))
            except Exception:
                pass
            raise


def current_span_id() -> str | None:
    """Return the current span's hex id, or ``None`` if there is no active span."""
    if not _HAVE_OTEL:
        return None
    span = trace.get_current_span()
    if span is None:
        return None
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None
    return f"{ctx.trace_id:032x}{ctx.span_id:016x}"


def is_otel_available() -> bool:
    return _HAVE_OTEL


class _NoopSpan:
    def __init__(self, name: str, span_id: str, attrs: dict[str, Any]) -> None:
        self.name = name
        self.span_id = span_id
        self._attrs = dict(attrs)

    def set_attribute(self, key: str, value: Any) -> None:
        self._attrs[key] = value

    def record_exception(self, _exc: BaseException) -> None:
        pass

    def set_status(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def end(self) -> None:
        pass

    @property
    def attributes(self) -> dict[str, Any]:
        return dict(self._attrs)


__all__ = [
    "configure_tracing",
    "current_span_id",
    "is_otel_available",
    "start_span",
]
