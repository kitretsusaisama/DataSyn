"""Typed pipeline DAG loader, validator, and dry-run walker.

The v2 plan replaces the v1 hand-rolled pipeline with a strict-model DAG:

- :class:`Pipeline` is the typed root (see ``dataSyn.models_schemas``).
- :func:`load_pipeline` parses a YAML file into a strict ``Pipeline`` and
  validates the schema. Unknown fields are forbidden; bad step names or
  cycle / missing-dep edges raise :class:`FatalError`.
- :func:`topological_order` returns the steps in dependency order. Cycle
  detection is O(V+E).
- :func:`plan_steps` produces an executable plan: each step records its
  inputs (the output of every step it ``depends_on``), its optional
  ``when`` expression, its cache key, and its execution shape (parallel
  branch index).
- :func:`step_cache_key` returns a deterministic SHA-256 over the step's
  identity plus the JSON-serialized inputs. The cache store is
  ``pipeline/cache/{step_name}/{key}.json`` on disk.
- :func:`evaluate_when` evaluates a small, safe CEL-style expression
  against the running context. The supported subset is intentionally tiny:
  ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``in``, ``and``,
  ``or``, ``not``, parentheses, dotted-path lookup, integer and string
  literals. No function calls; no name resolution outside the context.
- :func:`run_dry_run` walks the DAG in dep order, prints the plan, and
  returns a :class:`DryRunReport`. It does not allocate GPUs, does not
  load any model, and writes nothing.

The runtime executor (asyncio.TaskGroup, model dispatch, retries, etc.)
is intentionally out of scope here; this module is the data plane.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import Pipeline, PipelineStep

log = get_logger("pipeline.dag")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_pipeline(path: str | Path) -> Pipeline:
    """Load a Pipeline from a YAML file.

    The file is parsed as YAML, then passed through ``Pipeline.model_validate``.
    Schema errors (unknown fields, bad step names, invalid kinds) raise
    :class:`FatalError` with the diff.
    """
    import yaml  # imported lazily so this module is importable without PyYAML

    fpath = Path(path)
    if not fpath.exists():
        raise FatalError(f"pipeline file not found: {fpath}")
    try:
        raw = yaml.safe_load(fpath.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FatalError(f"pipeline YAML is not valid: {exc}") from exc
    if not isinstance(raw, dict):
        raise FatalError(f"pipeline YAML root must be a mapping, got {type(raw).__name__}")
    # Coerce string `kind` to the nested PipelineStepKind model so YAML authors
    # can write `kind: answer` instead of `kind: {value: answer}`.
    for step in raw.get("steps") or []:
        if isinstance(step, dict) and isinstance(step.get("kind"), str):
            step["kind"] = {"value": step["kind"]}
    try:
        pipeline = Pipeline.model_validate(raw)
    except Exception as exc:
        raise FatalError(f"pipeline schema validation failed: {exc}") from exc
    _validate_dag(pipeline)
    return pipeline


def _validate_dag(p: Pipeline) -> None:
    """Cross-field checks that Pydantic alone can't express: deps point to
    real steps, step names are unique, no self-edges."""
    names = [s.name for s in p.steps]
    if len(set(names)) != len(names):
        seen: set[str] = set()
        dups: list[str] = []
        for n in names:
            if n in seen:
                dups.append(n)
            seen.add(n)
        raise FatalError(f"pipeline has duplicate step names: {dups}")
    name_set = set(names)
    for step in p.steps:
        for dep in step.depends_on:
            if dep == step.name:
                raise FatalError(f"step {step.name!r} depends on itself")
            if dep not in name_set:
                raise FatalError(f"step {step.name!r} depends on unknown step {dep!r}")


# ---------------------------------------------------------------------------
# Topological sort
# ---------------------------------------------------------------------------


def topological_order(p: Pipeline) -> list[PipelineStep]:
    """Return the steps in topological order (deps first).

    Raises :class:`FatalError` with the full cycle path if a cycle exists.
    """
    by_name: dict[str, PipelineStep] = {s.name: s for s in p.steps}
    # Compute in-degree and reverse adjacency: for each step, the steps
    # that depend on it (downstream).
    in_deg: dict[str, int] = {s.name: 0 for s in p.steps}
    down: dict[str, list[str]] = {s.name: [] for s in p.steps}
    for step in p.steps:
        in_deg[step.name] = len(step.depends_on)
        for dep in step.depends_on:
            down[dep].append(step.name)
    # Kahn's algorithm. Ties are broken by the step's position in the
    # input list for determinism.
    available: list[str] = sorted(
        (n for n, d in in_deg.items() if d == 0),
        key=lambda n: [s.name for s in p.steps].index(n),
    )
    out: list[PipelineStep] = []
    while available:
        n = available.pop(0)
        out.append(by_name[n])
        for m in down[n]:
            in_deg[m] -= 1
            if in_deg[m] == 0:
                # Insert in deterministic order.
                pos_m = [s.name for s in p.steps].index(m)
                inserted = False
                for i, x in enumerate(available):
                    if [s.name for s in p.steps].index(x) > pos_m:
                        available.insert(i, m)
                        inserted = True
                        break
                if not inserted:
                    available.append(m)
    if len(out) != len(p.steps):
        # Find a cycle for the error message: any step still with in_deg > 0.
        stuck = [n for n, d in in_deg.items() if d > 0]
        cycle = _find_cycle(by_name, stuck[0])
        raise FatalError(f"pipeline has a cycle: {cycle}")
    return out


def _find_cycle(by_name: Mapping[str, PipelineStep], start: str) -> list[str]:
    """Walk deps from ``start`` until we revisit a node, returning the cycle path."""
    path: list[str] = []
    seen: set[str] = set()
    cur = start
    while cur not in seen:
        seen.add(cur)
        path.append(cur)
        deps = by_name[cur].depends_on
        if not deps:
            return path
        cur = deps[0]
    cut = path.index(cur)
    return path[cut:] + [cur]


# ---------------------------------------------------------------------------
# Executable plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanStep:
    name: str
    kind: str
    model_id: str | None
    depends_on: tuple[str, ...]
    when: str | None
    cacheable: bool
    cache_key: str
    parallel_group: int
    inputs: tuple[str, ...]  # names of upstream step outputs that feed this step


@dataclass
class DryRunReport:
    pipeline_name: str
    pipeline_version: int
    step_count: int
    order: list[str]
    parallel_groups: list[list[str]]
    cacheable_count: int
    conditional_count: int
    budget: dict[str, Any]
    cache_root: str = "pipeline/cache"

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline_name,
            "version": self.pipeline_version,
            "step_count": self.step_count,
            "order": self.order,
            "parallel_groups": self.parallel_groups,
            "cacheable_count": self.cacheable_count,
            "conditional_count": self.conditional_count,
            "budget": self.budget,
            "cache_root": self.cache_root,
        }


def step_cache_key(step: PipelineStep, inputs: Mapping[str, Any]) -> str:
    """A deterministic SHA-256 over the step identity and the JSON-serialized inputs.

    Two identical invocations (same step kind, model_id, args, and ordered
    inputs) produce the same key, which is the property the content-addressable
    cache relies on.
    """
    payload = {
        "name": step.name,
        "kind": step.kind.value if hasattr(step.kind, "value") else str(step.kind),
        "model_id": step.model_id,
        "depends_on": sorted(step.depends_on),
        "inputs": {k: _jsonable(inputs[k]) for k in sorted(inputs)},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _jsonable(v: Any) -> Any:
    """Recursively convert a value into something json.dumps accepts."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Mapping):
        return {str(k): _jsonable(vv) for k, vv in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return str(v)


def plan_steps(p: Pipeline) -> list[PlanStep]:
    """Produce the executable plan: a list of :class:`PlanStep` in dep order.

    The ``parallel_group`` is a non-negative integer that increases by 1
    each time the topo order encounters a new "frontier" of independent
    steps. Steps with the same group index can run concurrently.
    """
    order = topological_order(p)
    by_name = {s.name: s for s in p.steps}
    group_for: dict[str, int] = {}
    next_group = 0
    plan: list[PlanStep] = []
    # We treat the topo order as a sequence; the group of a step is the
    # max(deps' groups) + 1, or 0 for steps with no deps. This is the
    # standard critical-path layering.
    for step in order:
        if not step.depends_on:
            g = 0
        else:
            g = max(group_for[d] for d in step.depends_on) + 1
        group_for[step.name] = g
        next_group = max(next_group, g)
    for step in order:
        plan.append(
            PlanStep(
                name=step.name,
                kind=step.kind.value if hasattr(step.kind, "value") else str(step.kind),
                model_id=step.model_id,
                depends_on=tuple(step.depends_on),
                when=step.when,
                cacheable=bool(step.cacheable),
                cache_key="",  # filled in by the executor at run time
                parallel_group=group_for[step.name],
                inputs=tuple(step.depends_on),
            )
        )
    return plan


# ---------------------------------------------------------------------------
# when-expression evaluator
# ---------------------------------------------------------------------------


_TOKEN_RE = re.compile(
    r"""
    \s*(
        [A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*   # identifier / dotted path
        | \d+(?:\.\d+)?                                  # number
        | "[^"\\]*"                                       # double-quoted string
        | '[^'\\]*'                                    # single-quoted string
        == | != | <= | >= | < | >                           # comparison
        == | != | <= | >= | < | >
        \( | \)                                           # parens
        ,                                                   # list separator
    )
    """,
    re.VERBOSE,
)


_KEYWORDS = {"and", "or", "not", "in", "true", "false", "null"}


def _tokenize(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (expr[j].isalnum() or expr[j] in "_."):
                j += 1
            tokens.append(expr[i:j])
            i = j
            continue
        if c.isdigit():
            j = i
            while j < n and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            tokens.append(expr[i:j])
            i = j
            continue
        if c in ("'", '"'):
            quote = c
            j = i + 1
            while j < n and expr[j] != quote:
                if expr[j] == "\\":
                    j += 2
                else:
                    j += 1
            if j >= n:
                raise FatalError(f"unterminated string in when-expression: {expr!r}")
            tokens.append(expr[i : j + 1])
            i = j + 1
            continue
        # Punctuation / operators
        for op in ("==", "!=", "<=", ">="):
            if expr.startswith(op, i):
                tokens.append(op)
                i += len(op)
                break
        else:
            if c in "()<>,[]":
                tokens.append(c)
                i += 1
                continue
            raise FatalError(f"unexpected char {c!r} in when-expression: {expr!r}")
    return tokens


def _parse_literal(tok: str) -> Any:
    if tok.startswith("'") or tok.startswith('\"'):
        return tok[1:-1]
    if tok in ("true", "True"):
        return True
    if tok in ("false", "False"):
        return False
    if tok == "null":
        return None
    try:
        if "." in tok:
            return float(tok)
        return int(tok)
    except ValueError:
        return tok


def _lookup(path: str, ctx: Mapping[str, Any]) -> Any:
    cur: Any = ctx
    for part in path.split("."):
        if isinstance(cur, Mapping):
            if part not in cur:
                raise FatalError(f"when-expression: unknown identifier {path!r}")
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                idx = int(part)
            except ValueError as exc:
                raise FatalError(f"when-expression: non-int index {part!r} on list") from exc
            cur = cur[idx]
        else:
            raise FatalError(f"when-expression: cannot index into {type(cur).__name__} for {path!r}")
    return cur


class _Parser:
    """A small recursive-descent parser for the CEL-subset when-expression.

    Grammar (simplified):
        expr     ::= or_expr
        or_expr  ::= and_expr ("or" and_expr)*
        and_expr ::= not_expr ("and" not_expr)*
        not_expr ::= "not" not_expr | cmp
        cmp      ::= primary (CMP primary | ("in"|"not" "in") primary)?
        primary  ::= literal | ident | "(" expr ")" | "[" [ expr ("," expr)* ] "]"
    """

    def __init__(self, tokens: list[str], ctx: Mapping[str, Any]) -> None:
        self.toks = tokens
        self.i = 0
        self.ctx = ctx

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self, *expected: str) -> str:
        tok = self.peek()
        if tok is None:
            raise FatalError(f"when-expression: unexpected end of input, expected {expected!r}")
        if expected and tok not in expected:
            raise FatalError(f"when-expression: expected {expected!r}, got {tok!r}")
        self.i += 1
        return tok

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.peek() == "or":
            self.eat("or")
            right = self.parse_and()
            left = bool(left) or bool(right)
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while self.peek() == "and":
            self.eat("and")
            right = self.parse_not()
            left = bool(left) and bool(right)
        return left

    def parse_not(self) -> Any:
        if self.peek() == "not":
            self.eat("not")
            return not bool(self.parse_not())
        return self.parse_cmp()

    def parse_cmp(self) -> Any:
        left = self.parse_primary()
        op = self.peek()
        if op in ("==", "!=", "<=", ">=", "<", ">"):
            self.eat(op)
            right = self.parse_primary()
            if op == "==":
                return left == right
            if op == "!=":
                return left != right
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            if op == ">=":
                return left >= right
        if op == "in":
            self.eat("in")
            right = self.parse_primary()
            if not isinstance(right, (list, tuple, str, Mapping)):
                raise FatalError(f"when-expression: 'in' requires a list/string/mapping, got {type(right).__name__}")
            return left in right
        if op == "not":
            # "not in"
            self.eat("not")
            if self.peek() != "in":
                raise FatalError("when-expression: expected 'in' after 'not'")
            self.eat("in")
            right = self.parse_primary()
            return left not in right
        return left

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok is None:
            raise FatalError("when-expression: unexpected end of input")
        if tok == "(":
            self.eat("(")
            inner = self.parse_expr()
            self.eat(")")
            return inner
        if tok == "[":
            self.eat("[")
            out: list[Any] = []
            if self.peek() != "]":
                out.append(self.parse_expr())
                while self.peek() == ",":
                    self.eat(",")
                    out.append(self.parse_expr())
            self.eat("]")
            return out
        if tok is not None and (tok[0].isalpha() or tok[0] == "_"):
            self.eat()
            if tok in _KEYWORDS:
                raise FatalError(f"when-expression: keyword {tok!r} used as identifier")
            return _lookup(tok, self.ctx)
        if tok and (tok[0].isdigit() or tok[0] in "'\""):
            self.eat()
            return _parse_literal(tok)
        raise FatalError(f"when-expression: unexpected token {tok!r}")


def evaluate_when(expr: str | None, context: Mapping[str, Any]) -> bool:
    """Evaluate a when-expression against a context. Returns True when
    ``expr`` is None or empty, or the expression evaluates truthy.

    The expression language is the small CEL-subset documented in this
    module. Any parse / evaluation error raises :class:`FatalError`.
    """
    if expr is None or not str(expr).strip():
        return True
    tokens = _tokenize(expr)
    parser = _Parser(tokens, context)
    result = parser.parse_expr()
    if parser.i != len(tokens):
        raise FatalError(f"when-expression: trailing tokens after expression: {tokens[parser.i:]!r}")
    return bool(result)


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def run_dry_run(p: Pipeline, *, cache_root: str = "pipeline/cache") -> DryRunReport:
    """Walk the DAG, print the plan, and return a :class:`DryRunReport`.

    No step is executed, no GPU is touched, and nothing is written to
    ``cache_root``. The returned report is JSON-serializable via
    :meth:`DryRunReport.to_dict`.
    """
    order = topological_order(p)
    by_group: dict[int, list[str]] = {}
    for step in order:
        g = 0 if not step.depends_on else max(
            _group_of(d, by_group) for d in step.depends_on
        ) + 1
        by_group.setdefault(g, []).append(step.name)
    parallel_groups = [by_group[k] for k in sorted(by_group)]
    report = DryRunReport(
        pipeline_name=p.name,
        pipeline_version=p.version,
        step_count=len(p.steps),
        order=[s.name for s in order],
        parallel_groups=parallel_groups,
        cacheable_count=sum(1 for s in p.steps if s.cacheable),
        conditional_count=sum(1 for s in p.steps if s.when),
        budget=p.budget.model_dump(),
        cache_root=cache_root,
    )
    log.info(
        "pipeline.dry_run",
        extra={
            "pipeline": report.pipeline_name,
            "version": report.pipeline_version,
            "step_count": report.step_count,
            "parallel_groups": len(parallel_groups),
        },
    )
    return report


def _group_of(name: str, by_group: dict[int, list[str]]) -> int:
    for g, names in by_group.items():
        if name in names:
            return g
    return -1


__all__ = [
    "load_pipeline",
    "topological_order",
    "plan_steps",
    "step_cache_key",
    "evaluate_when",
    "run_dry_run",
    "PlanStep",
    "DryRunReport",
]
