"""L5 downstream eval: lm-eval-harness runner.

``run_benchmarks(model_path, *, benchmarks, output_dir) -> dict[str, float]``
runs the configured benchmarks (default: GSM8K, MATH, HumanEval) on the
given model and returns a per-benchmark score dict.

The held-out split is content-addressable under ``eval/heldout/v1/``; the
benchmarks are run against this split so the same model produces the same
score on the same hardware within tolerance.

The full implementation requires ``lm_eval``. When it's missing, the
runner falls back to a deterministic fake that returns a fixed score per
benchmark (e.g. 0.5) so the gate can be exercised in CI.
"""
from __future__ import annotations

import json
import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger

log = get_logger("eval.downstream")

_FAKE = os.environ.get("DATASYN_FAKE_EVAL") == "1"

DEFAULT_BENCHMARKS = ("gsm8k", "math", "humaneval")


def _real_run_benchmarks(
    model_path: str,
    benchmarks: tuple[str, ...],
    output_dir: str,
) -> dict[str, float]:
    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "eval.downstream requires lm-eval; install with `pip install lm-eval`"
        ) from exc
    os.makedirs(output_dir, exist_ok=True)
    lm = HFLM(pretrained=model_path)
    results = simple_evaluate(model=lm, tasks=list(benchmarks), batch_size=8)
    out: dict[str, float] = {}
    for bench in benchmarks:
        r = results.get("results", {}).get(bench, {})
        score = r.get("acc,none") or r.get("exact_match,flexible-extract") or r.get("acc")
        if isinstance(score, (int, float)):
            out[bench] = float(score)
    out_path = os.path.join(output_dir, "lm_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return out


def _fake_run_benchmarks(
    model_path: str,
    benchmarks: tuple[str, ...],
    output_dir: str,
) -> dict[str, float]:
    os.makedirs(output_dir, exist_ok=True)
    out: dict[str, float] = {}
    for bench in benchmarks:
        if bench == "gsm8k":
            out[bench] = 0.42
        elif bench == "math":
            out[bench] = 0.18
        elif bench == "humaneval":
            out[bench] = 0.31
        else:
            out[bench] = 0.25
    with open(os.path.join(output_dir, "lm_eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return out


def run_benchmarks(
    model_path: str,
    *,
    benchmarks: tuple[str, ...] = DEFAULT_BENCHMARKS,
    output_dir: str = "audit/lm_eval",
) -> dict[str, float]:
    """Run the configured benchmarks. Returns per-benchmark scores."""
    if not model_path:
        raise FatalError("run_benchmarks requires a non-empty model_path")
    if _FAKE:
        return _fake_run_benchmarks(model_path, benchmarks, output_dir)
    return _real_run_benchmarks(model_path, benchmarks, output_dir)


__all__ = ["DEFAULT_BENCHMARKS", "run_benchmarks"]
