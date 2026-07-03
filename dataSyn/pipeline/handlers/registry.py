"""Handler registry: maps PipelineStepKind.value to a StepHandler.

The dataSyn.pipeline.handlers.registry.default_handlers function returns
the production mapping. The mapping is intentionally small: every DAG
that uses a kind not present here falls back to the executor built-in
passthrough handler, which is safe but not useful for production data.
Wire a real handler in your application code via::

    from dataSyn.pipeline.executor import run_pipeline
    from dataSyn.pipeline.handlers.registry import default_handlers

    handlers = default_handlers()
    handlers["answer"] = my_answer_handler
    report = run_pipeline(pipeline, handlers=handlers, ...)
"""
from __future__ import annotations

from typing import Any

from dataSyn.logging import get_logger
from dataSyn.pipeline.executor import StepHandler

log = get_logger("pipeline.handlers.registry")


def make_dedup_handler() -> StepHandler:
    from dataSyn.pipeline.handlers.dedup import make_dedup_handler as _m

    return _m()


def default_handlers() -> dict[str, StepHandler]:
    """Return the production StepHandler mapping.

    Kinds without a built-in handler are absent from the mapping; the
    executor falls back to its passthrough handler for those, which is
    safe for dry-runs and tests.
    """
    return {
        "dedup": make_dedup_handler(),
    }


__all__ = ["default_handlers", "make_dedup_handler"]
