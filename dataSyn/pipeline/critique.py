"""Per-answer critique.

The critic model (default: Phi-3.5-mini) reviews each answer and returns a
structured ``{strengths, weaknesses, verdict}`` JSON object. The pipeline
orchestrator decides whether to keep, revise, or drop the answer based on
``verdict`` and the L3 score assigned downstream.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.ids import record_id
from dataSyn.logging import get_logger
from dataSyn.models.inference import generate
from dataSyn.models.pool import ModelPool
from dataSyn.observability.traces import start_span

log = get_logger("pipeline.critique")

_FAKE = os.environ.get("DATASYN_FAKE_INFERENCE") == "1"

_CRITIQUE_PROMPT = (
    "You are a strict reviewer. Given the following question and answer, "
    "respond ONLY with a JSON object of the form "
    '{"strengths": [string,...], "weaknesses": [string,...], '
    '"verdict": "keep" | "revise" | "drop"}. '
    "Be specific; no prose outside the JSON."
)


def critique_answers(
    question: str,
    answers: list[dict[str, Any]],
    *,
    critic_id: str,
    pool: ModelPool | None = None,
    seed: int = 42,
    batch_id: str = "",
) -> list[dict[str, Any]]:
    """Return a critique for each answer."""
    out: list[dict[str, Any]] = []
    with start_span("pipeline.critique", **{"critic.id": critic_id, "answers": len(answers)}):
        for ans in answers:
            if _FAKE:
                out.append(_fake_critique(question, ans, critic_id, seed))
                continue
            prompt = f"{_CRITIQUE_PROMPT}\n\nQ: {question}\n\nA: {ans['answer']}\n\nJSON:"
            pool_obj = pool or ModelPool(max_size=1)
            loaded = pool_obj.acquire(critic_id, timeout=120.0)
            try:
                res = generate(
                    loaded,
                    prompt,
                    max_new_tokens=256,
                    temperature=0.0,
                    top_p=1.0,
                    seed=seed,
                )
            finally:
                pool_obj.release(critic_id)
            try:
                parsed = _parse_critique(res["text"])
            except ValueError as exc:
                log.warning("critique.parse_failed", extra={"err": str(exc)})
                parsed = {
                    "strengths": [],
                    "weaknesses": ["critique parse failed"],
                    "verdict": "revise",
                }
            cid = record_id(
                record_type="critique",
                category="pipeline/critique",
                domain="multi_model",
                canonical_prompt=question,
                model_revision=res["revision_sha"],
                prompt_template_id="critique_v1",
                prompt_seed=seed,
                nonce=f"{ans['model_id']}:{ans['id']}",
            )
            out.append({
                "id": cid,
                "model_id": critic_id,
                "answer_id": ans["id"],
                "answer_model": ans["model_id"],
                "strengths": parsed.get("strengths", []),
                "weaknesses": parsed.get("weaknesses", []),
                "verdict": parsed.get("verdict", "revise"),
                "raw": res["text"][:2000],
                "provenance": {
                    "model_id": critic_id,
                    "model_revision": res["revision_sha"],
                    "prompt_template_id": "critique_v1",
                    "prompt_template_sha": _TEMPLATE_SHA,
                    "seed": res["seed"],
                    "batch_id": batch_id,
                },
            })
    return out


_TEMPLATE_SHA = "sha256:0000000000000000000000000000000000000000000000000000crtc01"


def _parse_critique(text: str) -> dict[str, Any]:
    """Extract a JSON object from the model's response. Falls back to a
    truncated parse if the response is malformed."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object found in critique response")
    snippet = m.group(0)
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        snippet_fixed = snippet.replace("\n", " ")
        return json.loads(snippet_fixed)


def _fake_critique(question: str, ans: dict[str, Any], critic_id: str, seed: int) -> dict[str, Any]:
    return {
        "id": f"crit_fake_{ans['id']}",
        "model_id": critic_id,
        "answer_id": ans["id"],
        "answer_model": ans["model_id"],
        "strengths": ["addresses the question"],
        "weaknesses": [],
        "verdict": "keep",
        "raw": "(fake critique)",
        "provenance": {
            "model_id": critic_id,
            "model_revision": f"fake_sha_{critic_id}",
            "prompt_template_id": "critique_v1",
            "prompt_template_sha": _TEMPLATE_SHA,
            "seed": int(seed),
            "batch_id": "",
        },
    }


__all__ = ["critique_answers"]
