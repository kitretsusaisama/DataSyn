"""Pipeline executor: walks the typed DAG, runs each step, caches outputs.

This is the runtime half of Phase 3 (the data plane lives in
``dataSyn.pipeline.dag``). The executor takes a :class:`Pipeline` (already
topo-sorted) plus a registry of :class:`StepHandler` callables, walks the
DAG one parallel group at a time, evaluates each step's optional
``when`` expression, checks the content-addressable cache, runs the
handler with retries, and writes the result back to the cache. Any
non-retryable error short-circuits the run with ``finished_reason="error"``;
exhausting a budget short-circuits with ``finished_reason="budget"``.

The executor is intentionally framework-light:

- Parallel groups run on a thread pool (stdlib ``concurrent.futures``)
  so it works on Windows and POSIX without asyncio gymnastics. Steps
  that need asyncio (HTTP, async models) can opt in by returning a
  coroutine from their handler; the executor awaits it.
- Handlers are plain callables. The built-in registry is empty; tests
  inject handlers by name. Production wires real handlers (model
  dispatch, dedup sweep, audit) in a follow-up.
- The cache is a content-addressable JSON store under
  ``pipeline/cache/{step_name}/{key}.json``; cache hits never invoke
  the handler.

The full output of a run is captured in :class:`ExecutionReport` so
the release gate and the audit pipeline can diff or replay it.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

from dataSyn.errors import DataSynError, FatalError, TransientError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import Pipeline, PipelineStep, RunBudget
from dataSyn.pipeline.dag import (
    PlanStep,
    evaluate_when,
    plan_steps,
    step_cache_key,
    topological_order,
)

log = get_logger("pipeline.executor")


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class StepHandler(Protocol):
    """A callable that runs a single pipeline step.

    Receives a :class:`StepContext` and returns a JSON-serializable value
    (or an awaitable that resolves to one). Raising :class:`TransientError`
    signals a retryable failure; raising any other
    :class:`DataSynError` (or any exception) signals a permanent failure
    that aborts the run.
    """

    def __call__(self, ctx: "StepContext") -> Any:  # pragma: no cover - protocol
        ...


@dataclass
class StepContext:
    """Everything a step handler needs."""

    step: PipelineStep
    inputs: dict[str, Any]  # outputs of upstream steps, keyed by step name
    cache_key: str
    attempt: int = 1


@dataclass
class StepOutput:
    """A single step's recorded output."""

    name: str
    value: Any
    cache_key: str
    cache_hit: bool
    attempts: int
    elapsed_s: float
    skipped: bool = False  # True when the when-expression evaluated False
    error: str | None = None  # populated on permanent failure


@dataclass
class ExecutionReport:
    """The full result of running a pipeline."""

    pipeline_name: str
    pipeline_version: int
    order: list[str]
    outputs: dict[str, StepOutput]
    cache_hits: int
    cache_misses: int
    total_elapsed_s: float
    finished_reason: str  # "ok" | "error" | "budget" | "skipped"
    failed_step: str | None = None
    skipped_steps: list[str] = field(default_factory=list)
    budget: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pipeline": self.pipeline_name,
            "version": self.pipeline_version,
            "order": self.order,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "total_elapsed_s": self.total_elapsed_s,
            "finished_reason": self.finished_reason,
            "failed_step": self.failed_step,
            "skipped_steps": self.skipped_steps,
            "budget": self.budget,
            "outputs": {
                n: {
                    "cache_hit": o.cache_hit,
                    "cache_key": o.cache_key,
                    "attempts": o.attempts,
                    "elapsed_s": o.elapsed_s,
                    "skipped": o.skipped,
                    "error": o.error,
                }
                for n, o in self.outputs.items()
            },
        }
        return out


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class StepOutputCache:
    """Content-addressable JSON store keyed by ``step_cache_key``.

    The store layout is ``{root}/{step_name}/{key}.json``. Each file is a
    JSON document ``{"key": str, "value": <jsonable>, "stored_at": iso}``.
    All public methods are thread-safe.
    """

    def __init__(self, root: str | os.PathLike[str] = "pipeline/cache") -> None:
        self._root = str(root)
        self._lock = threading.Lock()
        os.makedirs(self._root, exist_ok=True)

    @property
    def root(self) -> str:
        return self._root

    def _path_for(self, step: PipelineStep, key: str) -> str:
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in step.name)
        if not safe_name:
            safe_name = "_"
        return os.path.join(self._root, safe_name, f"{key}.json")

    def get(self, step: PipelineStep, key: str) -> Any | None:
        path = self._path_for(step, key)
        if not os.path.exists(path):
            return None
        try:
            with self._lock, open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
        if doc.get("key") != key:
            # Key collision or write race; treat as miss.
            return None
        return doc.get("value")

    def put(self, step: PipelineStep, key: str, value: Any) -> None:
        path = self._path_for(step, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        doc = {"key": key, "value": _jsonable(value), "stored_at": time.time()}
        with self._lock:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2, sort_keys=True)

    def clear(self) -> None:
        """Remove every cached output. Used by tests."""
        with self._lock:
            for dirpath, _dirs, files in os.walk(self._root):
                for fn in files:
                    try:
                        os.remove(os.path.join(dirpath, fn))
                    except OSError:
                        pass


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    return str(v)


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


# Per-step retry policy: at most ``step.retry + 1`` attempts total.
def _attempts_for(step: PipelineStep) -> int:
    return max(1, int(step.retry) + 1)


def _call_handler(handler: StepHandler, ctx: StepContext) -> Any:
    """Call the handler, awaiting it if it returned a coroutine."""
    result = handler(ctx)
    if inspect.isawaitable(result):
        return asyncio.run(result)  # safe: each call runs in its own thread
    return result


def _make_default_handler() -> StepHandler:
    """A passthrough handler used when the kind has no registered handler.

    Useful for dry-run / demo pipelines. Returns the joined inputs as a dict
    so the next step can index them.
    """

    def _default(ctx: StepContext) -> Any:
        if not ctx.inputs:
            return {"ok": True, "step": ctx.step.name, "kind": ctx.step.kind.value if hasattr(ctx.step.kind, "value") else str(ctx.step.kind)}
        # Default: copy the inputs through, tagging the step name.
        return {"ok": True, "step": ctx.step.name, "based_on": dict(ctx.inputs)}

    return _default


def _run_one_step(
    step: PipelineStep,
    outputs: dict[str, StepOutput],
    initial: dict[str, Any],
    cache: StepOutputCache | None,
    handlers_map: dict[str, StepHandler],
    budget: RunBudget,
    started: float,
    skipped: list[str],
    cost_now: float,
    cache_hits_ref: list[int],
    cache_misses_ref: list[int],
) -> None:
    """Run a single step: when-gate, cache check, handler dispatch with retries.

    Writes the result to ``outputs[step.name]`` in place. ``cache_hits_ref`` and
    ``cache_misses_ref`` are 1-element lists used as mutable counters (so
    concurrent calls in the same parallel group can update them safely).
    """
    elapsed = time.monotonic() - started
    if elapsed > budget.max_wallclock_s:
        outputs[step.name] = StepOutput(
            name=step.name, value=None, cache_key="", cache_hit=False,
            attempts=0, elapsed_s=0.0, error="budget: wallclock exceeded",
        )
        return
    if cost_now > budget.max_cost_usd:
        outputs[step.name] = StepOutput(
            name=step.name, value=None, cache_key="", cache_hit=False,
            attempts=0, elapsed_s=0.0, error="budget: cost exceeded",
        )
        return

    upstream = {n: outputs[n].value for n in step.depends_on}
    eval_ctx = dict(initial)
    eval_ctx.update(upstream)
    try:
        gate = evaluate_when(step.when, eval_ctx)
    except FatalError as exc:
        outputs[step.name] = StepOutput(
            name=step.name, value=None, cache_key="", cache_hit=False,
            attempts=0, elapsed_s=0.0, error=f"when-expression: {exc}",
        )
        return
    if not gate:
        skipped.append(step.name)
        outputs[step.name] = StepOutput(
            name=step.name, value=None, cache_key="", cache_hit=False,
            attempts=0, elapsed_s=0.0, skipped=True,
        )
        log.info("pipeline.step.skipped", extra={"step": step.name, "when": step.when})
        return

    key = step_cache_key(step, upstream)
    if cache is not None and step.cacheable:
        cached = cache.get(step, key)
        if cached is not None:
            cache_hits_ref[0] += 1
            outputs[step.name] = StepOutput(
                name=step.name, value=cached, cache_key=key,
                cache_hit=True, attempts=0, elapsed_s=0.0,
            )
            log.info("pipeline.step.cache_hit", extra={"step": step.name, "key": key[:12]})
            return

    handler = handlers_map.get(step.kind.value if hasattr(step.kind, "value") else str(step.kind)) or _make_default_handler()
    attempts = _attempts_for(step)
    step_started = time.monotonic()
    last_err: Exception | None = None
    handler_inputs = dict(upstream)
    handler_inputs["__initial__"] = initial
    for attempt in range(1, attempts + 1):
        ctx = StepContext(step=step, inputs=handler_inputs, cache_key=key, attempt=attempt)
        try:
            value = _call_handler(handler, ctx)
            step_elapsed = time.monotonic() - step_started
            if cache is not None and step.cacheable:
                cache.put(step, key, value)
                cache_misses_ref[0] += 1
            outputs[step.name] = StepOutput(
                name=step.name, value=value, cache_key=key,
                cache_hit=False, attempts=attempt, elapsed_s=float(step_elapsed),
            )
            log.info(
                "pipeline.step.ok",
                extra={"step": step.name, "attempts": attempt, "elapsed_s": step_elapsed, "key": key[:12]},
            )
            return
        except TransientError as exc:
            last_err = exc
            log.warning(
                "pipeline.step.retry",
                extra={"step": step.name, "attempt": attempt, "max": attempts, "err": str(exc)},
            )
            continue
        except DataSynError as exc:
            last_err = exc
            break
        except Exception as exc:  # non-DataSyn exception: permanent
            last_err = exc
            break
    # Retries exhausted or permanent failure.
    if last_err is not None:
        outputs[step.name] = StepOutput(
            name=step.name, value=None, cache_key=key,
            cache_hit=False, attempts=attempts,
            elapsed_s=float(time.monotonic() - step_started),
            error=f"{type(last_err).__name__}: {last_err}",
        )
        log.error(
            "pipeline.step.error",
            extra={"step": step.name, "err": str(last_err), "type": type(last_err).__name__},
        )


def run_pipeline(
    pipeline: Pipeline,
    *,
    initial_context: Mapping[str, Any] | None = None,
    handlers: Mapping[str, StepHandler] | None = None,
    cache: StepOutputCache | None = None,
    budget: RunBudget | None = None,
    cost_charged_usd: float = 0.0,
    max_parallel: int = 4,
) -> ExecutionReport:
    """Run a typed Pipeline. Returns an :class:`ExecutionReport`.

    Parameters
    ----------
    pipeline:
        The strict-model Pipeline to execute. Must already pass schema and
        cross-field validation (use ``load_pipeline`` or ``Pipeline.model_validate``).
    initial_context:
        A mapping seeded into the evaluation context for ``when`` expressions
        and made available to handlers as ``ctx.inputs["__initial__"]``.
    handlers:
        Mapping of ``kind.value -> StepHandler``. A handler that is missing
        for a given kind falls back to :func:`_make_default_handler`.
    cache:
        Optional :class:`StepOutputCache`. When ``None``, runs are uncached
        (every step invokes its handler).
    budget:
        Optional :class:`RunBudget`. When any budget counter is exceeded, the
        run short-circuits with ``finished_reason="budget"``.
    cost_charged_usd:
        Caller-supplied cost-so-far (for example, from ``utils.cost``). The
        executor checks it against ``budget.max_cost_usd`` at every step.
    max_parallel:
        Upper bound on the thread pool's worker count. Defaults to 4.
    """
    if not pipeline.steps:
        raise FatalError("run_pipeline: pipeline has no steps")

    order = topological_order(pipeline)
    by_name = {s.name: s for s in pipeline.steps}
    handlers_map = dict(handlers or {})
    cache = cache  # may be None
    budget = budget or RunBudget()
    initial = dict(initial_context or {})

    outputs: dict[str, StepOutput] = {}
    cache_hits = 0
    cache_misses = 0
    failed_step: str | None = None
    finished_reason = "ok"
    cost_now = float(cost_charged_usd)
    started = time.monotonic()
    skipped: list[str] = []

    # Pre-compute parallel groups so we can run independent steps concurrently.
    plan = plan_steps(pipeline)
    group_of: dict[str, int] = {ps.name: ps.parallel_group for ps in plan}
    groups: dict[int, list[PipelineStep]] = {}
    for step in order:
        groups.setdefault(group_of[step.name], []).append(step)

    pool = ThreadPoolExecutor(max_workers=max(1, int(max_parallel)), thread_name_prefix="dataSyn-pipeline")
    try:
        for group_idx in sorted(groups):
            steps_in_group = groups[group_idx]
            # Submit all steps in this parallel group to the pool. Single-step
            # groups run inline (no pool hop) so the simple case is fast.
            # Outer budget check before dispatching the group.
            elapsed = time.monotonic() - started
            if elapsed > budget.max_wallclock_s:
                finished_reason = "budget"
                log.warning("pipeline.budget", extra={"reason": "wallclock", "elapsed_s": elapsed})
                break
            if cost_now > budget.max_cost_usd:
                finished_reason = "budget"
                log.warning("pipeline.budget", extra={"reason": "cost", "cost_usd": cost_now})
                break

            if len(steps_in_group) == 1:
                cache_hits_ref = [cache_hits]
                cache_misses_ref = [cache_misses]
                _run_one_step(
                    steps_in_group[0], outputs, initial, cache, handlers_map,
                    budget, started, skipped, cost_now, cache_hits_ref, cache_misses_ref,
                )
                cache_hits = cache_hits_ref[0]
                cache_misses = cache_misses_ref[0]
                out = outputs.get(steps_in_group[0].name)
                if out is not None and out.error is not None and not out.skipped:
                    if out.error.startswith("budget:"):
                        finished_reason = "budget"
                    else:
                        failed_step = steps_in_group[0].name
                        finished_reason = "error"
                    break
                continue

            cache_hits_ref = [cache_hits]
            cache_misses_ref = [cache_misses]
            futures = [pool.submit(
                _run_one_step,
                s, outputs, initial, cache, handlers_map, budget, started, skipped, cost_now,
                cache_hits_ref, cache_misses_ref,
            ) for s in steps_in_group]
            wait(futures)
            for f in futures:
                f.result()
            cache_hits = cache_hits_ref[0]
            cache_misses = cache_misses_ref[0]
            any_error = False
            budget_error = False
            for s in steps_in_group:
                o = outputs.get(s.name)
                if o is not None and o.error is not None and not o.skipped:
                    any_error = True
                    failed_step = s.name
                    if o.error.startswith("budget:"):
                        budget_error = True
            if any_error:
                finished_reason = "budget" if budget_error else "error"
                break
    finally:
        pool.shutdown(wait=False)

    total_elapsed = float(time.monotonic() - started)
    return ExecutionReport(
        pipeline_name=pipeline.name,
        pipeline_version=pipeline.version,
        order=[s.name for s in order],
        outputs=outputs,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        total_elapsed_s=total_elapsed,
        finished_reason=finished_reason,
        failed_step=failed_step,
        skipped_steps=skipped,
        budget=budget.model_dump(),
    )


__all__ = [
    "StepHandler",
    "StepContext",
    "StepOutput",
    "ExecutionReport",
    "StepOutputCache",
    "run_pipeline",
]
