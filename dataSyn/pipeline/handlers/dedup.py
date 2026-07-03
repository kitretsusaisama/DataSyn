"""Dedup handler: wraps dataSyn.dedup.run.run_dedup.

The handler reads a Storage-shaped object from
ctx.inputs["__initial__"]["storage"]. The cache key is the SHA-256
derived by the executor, so two DAG runs that see the same records
produce the same cache hit.
"""
from __future__ import annotations

from typing import Any

from dataSyn.dedup.run import run_dedup
from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.pipeline.executor import StepContext

log = get_logger("pipeline.handlers.dedup")


def make_dedup_handler() -> Any:
    """Return a StepHandler that runs the dedup sweep.

    The handler does not take arguments at construction time; per-step
    tuning is carried by the strict PipelineStep itself (retry,
    cacheable, when).
    """

    def _handler(ctx: StepContext) -> dict[str, Any]:
        initial = ctx.inputs.get("__initial__") or {}
        storage = initial.get("storage")
        if storage is None:
            raise FatalError(
                "dedup handler requires initial_context[\"storage\"]; "
                "pass it via run_pipeline(initial_context={\"storage\": ...})",
            )
        report = run_dedup(storage, fake=True)
        out = report.model_dump()
        out["__step__"] = ctx.step.name
        log.info(
            "pipeline.dedup.run",
            extra={"step": ctx.step.name, "clusters": out.get("clusters"), "duplicates": out.get("duplicates")},
        )
        return out

    return _handler


__all__ = ["make_dedup_handler"]
