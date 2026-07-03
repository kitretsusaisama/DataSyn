"""Multi-model answer generation.

For each model in ``ModelsConfig.answer`` (the default is Qwen, Phi, and
Gemma), call ``models.inference.generate`` and return all the answers
together with their provenance. The downstream ``pipeline.orchestrator``
picks the one with the highest L2 novelty at write time.

The real implementation uses ``models.inference.generate``; the fake path
emits one canned answer per model and is used by the smoke harness to keep
the test surface fast.
"""
from __future__ import annotations

import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.ids import record_id
from dataSyn.logging import get_logger
from dataSyn.models.inference import generate
from dataSyn.models.pool import ModelPool
from dataSyn.observability.traces import start_span
from dataSyn.utils.ratelimit import get_global as get_ratelimit
from dataSyn.utils.cost import get_global as get_cost

log = get_logger("pipeline.answer")

_FAKE = os.environ.get("DATASYN_FAKE_INFERENCE") == "1"


def answer_with_models(
    prompt: str,
    *,
    model_ids: list[str],
    pool: ModelPool | None = None,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    batch_id: str = "",
    manifest_revision: int = 0,
) -> list[dict[str, Any]]:
    """Run all ``model_ids`` on the same prompt; return a list of answer records.

    Each answer is enriched with provenance (model revision, prompt template
    sha, seed) and an ``id`` (the content-addressable record id).
    """
    if not model_ids:
        raise FatalError("answer_with_models requires at least one model_id")
    out: list[dict[str, Any]] = []
    with start_span("pipeline.answer", **{"models.count": len(model_ids)}):
        for mid in model_ids:
            if _FAKE:
                ans = _fake_answer(prompt, mid, seed)
            else:
                rl = get_ratelimit()
                if not rl.acquire(mid, timeout=60.0):
                    log.warning("rate_limit.timeout", extra={"model": mid})
                    continue
                pool_obj = pool or ModelPool(max_size=1)
                loaded = pool_obj.acquire(mid, timeout=120.0)
                try:
                    res = generate(
                        loaded,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )
                finally:
                    pool_obj.release(mid)
                ans = res
                get_cost().add(mid, res.get("cost_usd", 0.0))

            rec_id = record_id(
                record_type="sft",
                category="pipeline/answer",
                domain="multi_model",
                canonical_prompt=prompt,
                model_revision=ans["revision_sha"],
                prompt_template_id="answer_v1",
                prompt_seed=seed,
                nonce=mid,
            )
            out.append(
                {
                    "id": rec_id,
                    "model_id": mid,
                    "answer": ans["text"],
                    "tokens_in": ans["tokens_in"],
                    "tokens_out": ans["tokens_out"],
                    "finish_reason": ans["finish_reason"],
                    "latency_ms": ans["latency_ms"],
                    "cost_usd": ans.get("cost_usd", 0.0),
                    "provenance": {
                        "model_id": mid,
                        "model_revision": ans["revision_sha"],
                        "prompt_template_id": "answer_v1",
                        "prompt_template_sha": _TEMPLATE_SHA,
                        "seed": ans["seed"],
                        "batch_id": batch_id,
                        "manifest_revision": manifest_revision,
                        "span_id": None,
                    },
                }
            )
    return out


_TEMPLATE_SHA = "sha256:0000000000000000000000000000000000000000000000000000answv1"


def _fake_answer(prompt: str, model_id: str, seed: int) -> dict[str, Any]:
    return {
        "text": f"[{model_id} @ seed={seed}] {prompt[:60]}",
        "tokens_in": max(1, len(prompt.split())),
        "tokens_out": 32,
        "finish_reason": "eos",
        "seed": int(seed),
        "revision_sha": f"fake_sha_{model_id}",
        "latency_ms": 0,
        "cost_usd": 0.0,
    }


__all__ = ["answer_with_models"]
