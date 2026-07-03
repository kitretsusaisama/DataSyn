"""L3 evaluator: LLM-as-judge quality score 1-5.

Uses the judge model from ``ModelsConfig.judge`` (default: Qwen2.5-3B). The
judge prompt asks for a single integer 1..5 on a fixed rubric. The
response is parsed defensively; on parse failure the score is 0 and the
reason is recorded in ``EvalResult.reasons``.

When ``DATASYN_FAKE_INFERENCE=1``, the judge returns a deterministic
function of the answer length so the smoke harness can exercise the
pipeline without GPU.
"""
from __future__ import annotations

import os
import re
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models.inference import generate
from dataSyn.models.pool import ModelPool

log = get_logger("eval.judge")

_FAKE = os.environ.get("DATASYN_FAKE_INFERENCE") == "1"

_JUDGE_PROMPT = (
    "You are a strict quality judge. Given the following question and "
    "answer, rate the answer on a 1-5 integer scale where 1 = useless, "
    "3 = acceptable, 5 = excellent. Respond with ONLY a single integer "
    "1, 2, 3, 4, or 5 on a line by itself."
)


def judge_quality(
    record: dict[str, Any],
    *,
    judge_id: str = "qwen2.5-3b-instruct",
    pool: ModelPool | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Return an L3 ``EvalResult``-shaped dict for the record.

    The shape matches ``models_schemas.EvalResult``; callers can validate
    it through the strict model.
    """
    rid = str(record.get("id", "<unknown>"))
    if _FAKE:
        ans = str(record.get("answer", ""))
        score = _fake_score(ans)
        return {
            "layer": "L3",
            "record_id": rid,
            "ok": score >= 3.0,
            "score": score,
            "reasons": [],
            "extra": {"judge_id": judge_id, "fake": True},
        }
    prompt = f"{_JUDGE_PROMPT}\n\nQ: {record.get('question','')}\n\nA: {record.get('answer','')}"
    pool_obj = pool or ModelPool(max_size=1)
    loaded = pool_obj.acquire(judge_id, timeout=120.0)
    try:
        res = generate(loaded, prompt, max_new_tokens=8, temperature=0.0, top_p=1.0, seed=seed)
    finally:
        pool_obj.release(judge_id)
    try:
        score = _parse_score(res["text"])
    except ValueError as exc:
        log.warning("judge.parse_failed", extra={"err": str(exc), "raw": res["text"][:60]})
        return {
            "layer": "L3",
            "record_id": rid,
            "ok": False,
            "score": 0.0,
            "reasons": [f"judge parse failed: {exc}"],
            "extra": {"judge_id": judge_id, "raw": res["text"][:200]},
        }
    return {
        "layer": "L3",
        "record_id": rid,
        "ok": score >= 3.0,
        "score": float(score),
        "reasons": [],
        "extra": {"judge_id": judge_id, "judge_revision": res["revision_sha"]},
    }


def _parse_score(text: str) -> float:
    m = re.search(r"\b([1-5])\b", text)
    if not m:
        raise ValueError("no 1-5 score found in judge response")
    return float(m.group(1))


def _fake_score(answer: str) -> float:
    n = len(answer)
    if n < 20:
        return 1.0
    if n < 60:
        return 2.5
    if n < 200:
        return 3.5
    if n < 500:
        return 4.0
    return 4.5


__all__ = ["judge_quality"]
