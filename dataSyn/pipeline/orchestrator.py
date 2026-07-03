"""Pipeline orchestrator.

The orchestrator runs the answer -> critique -> verify chain. It returns a
list of verified records (one per model that produced a passing answer)
plus the per-step telemetry. The worker's ``_emit_record`` calls into this
in place of the hand-written templates; the smoke path is preserved by the
``DATASYN_FAKE_INFERENCE`` env var.
"""
from __future__ import annotations

from typing import Any

from dataSyn.errors import FatalError
from dataSyn.models.pool import ModelPool
from dataSyn.observability.traces import start_span
from dataSyn.pipeline.answer import answer_with_models
from dataSyn.pipeline.critique import critique_answers
from dataSyn.pipeline.verifier import verify


def orchestrate(
    question: str,
    *,
    answer_models: list[str],
    critic_model: str,
    pool: ModelPool | None = None,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    batch_id: str = "",
    manifest_revision: int = 0,
    min_answer_chars: int = 20,
    max_repeat_ngram: int = 3,
    license_allowlist: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run the pipeline. Return a list of verified record dicts.

    A record is included iff:
    - the answer passes the verifier (no placeholders, length ok, no
      repeating n-gram, license allowed),
    - the critic's verdict is ``keep`` or ``revise``.

    Dropped answers are silently filtered; callers can recover the
    full list by calling the sub-pipelines directly.
    """
    if not question:
        raise FatalError("orchestrate requires a non-empty question")
    if not answer_models:
        raise FatalError("orchestrate requires at least one answer model")
    with start_span("pipeline.orchestrate", **{"answers": len(answer_models)}):
        answers = answer_with_models(
            question,
            model_ids=answer_models,
            pool=pool,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            batch_id=batch_id,
            manifest_revision=manifest_revision,
        )
        critiques = critique_answers(
            question,
            answers,
            critic_id=critic_model,
            pool=pool,
            seed=seed,
            batch_id=batch_id,
        )
        out: list[dict[str, Any]] = []
        for ans, crit in zip(answers, critiques):
            if crit["verdict"] == "drop":
                continue
            candidate = {
                "id": ans["id"],
                "type": "sft",
                "category": "pipeline/answer",
                "domain": "multi_model",
                "difficulty": "medium",
                "question": question,
                "answer": ans["answer"],
                "source_models": [ans["model_id"]],
                "provenance": ans["provenance"],
                "license": {"spdx_id": "apache-2.0", "flags": [], "source": "model"},
                "created_at": ans["provenance"].get("created_at", ""),
                "schema_version": 1,
            }
            reasons = verify(
                candidate,
                min_answer_chars=min_answer_chars,
                max_repeat_ngram=max_repeat_ngram,
                license_allowlist=license_allowlist,
            )
            if reasons:
                continue
            out.append(candidate)
    return out


__all__ = ["orchestrate"]
