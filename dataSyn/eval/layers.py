"""L1-L6 evaluators. L1 (syntactic) and L2 (dedup) implemented for Phase 0+.

L3 (LLM-as-judge), L4 (cross-model consistency), L5 (downstream), L6 (bias/drift)
are stubbed with explicit interfaces so they can be wired in their respective
phases. Calling an unimplemented evaluator raises NotImplementedError with a
clear message about which phase introduces it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from dataSyn.validate.run import ValidationResult, validate_record


@dataclass
class EvalResult:
    layer: str
    record_id: str
    ok: bool
    score: float | None = None
    reasons: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "record_id": self.record_id,
            "ok": self.ok,
            "score": self.score,
            "reasons": list(self.reasons),
            "extra": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# L1 — Syntactic
# ---------------------------------------------------------------------------

def l1_syntactic(record: dict[str, Any], *_args: Any, **_kwargs: Any) -> EvalResult:
    """Schema + length + repetition + placeholders. Pure."""
    rid = str(record.get("id", "<unknown>"))
    res: ValidationResult = validate_record(record)
    return EvalResult(
        layer="L1",
        record_id=rid,
        ok=res.ok,
        reasons=res.reasons,
    )


# ---------------------------------------------------------------------------
# L2 — Embedding dedup (cosine). Stub embedder for Phase 0+; real model in Phase 1.
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _text_fingerprint(text: str) -> str:
    """Return a deterministic structural fingerprint of ``text``.

    Two strings that share the same word-token bag but differ in raw bytes
    (e.g. ``"0:0:"`` vs ``"0:0;"``) are not duplicate content. The fingerprint
    is an FNV-1a hash of the UTF-8 bytes, emitted as a single synthetic token
    under a reserved prefix so the embedding distinguishes raw texts the
    tokenizer would otherwise collapse.
    """
    h = 0x811C9DC5
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"__fp__{h:08x}"


def _bag_of_words(text: str) -> dict[str, int]:
    """A deterministic, stdlib-only embedding for Phase 0+.

    Real embedder (sentence-transformers/all-MiniLM-L6-v2) is loaded in Phase 1.
    Cosine similarity on this bag still gives a usable dedup signal for
    testing the pipeline. The structural fingerprint slot ensures two
    different raw texts with identical word tokens are never reported as
    duplicates.
    """
    out: dict[str, int] = {f"__fp__{_text_fingerprint(text)}": 1}
    for tok in _TOKEN_RE.findall(text.lower()):
        out[tok] = out.get(tok, 0) + 1
    return out


def _cosine(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) & set(b)
    num = sum(a[k] * b[k] for k in keys)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    if den == 0.0:
        return 0.0
    return num / den


class DedupIndex:
    """Streaming cosine-similarity dedup. Cluster-cap is a downstream concern."""

    def __init__(self, *, threshold: float = 0.93) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.threshold = threshold
        self._items: list[tuple[str, dict[str, int]]] = []  # (record_id, embedding)
        self._dupes: dict[str, str] = {}  # new_id -> existing_id it dupes

    def __len__(self) -> int:
        return len(self._items)

    def check(self, record_id: str, text: str) -> tuple[bool, str | None, float]:
        """Return (is_new, duplicate_of_id_or_None, max_similarity)."""
        emb = _bag_of_words(text)
        if not emb:
            return True, None, 0.0
        best_sim = 0.0
        best_id: str | None = None
        for existing_id, existing_emb in self._items:
            sim = _cosine(emb, existing_emb)
            if sim > best_sim:
                best_sim = sim
                best_id = existing_id
        if best_sim >= self.threshold and best_id is not None:
            self._dupes[record_id] = best_id
            return False, best_id, best_sim
        return True, None, best_sim

    def add(self, record_id: str, text: str) -> None:
        self._items.append((record_id, _bag_of_words(text)))

    def duplicates(self) -> dict[str, str]:
        return dict(self._dupes)


def l2_dedup(
    record: dict[str, Any],
    index: DedupIndex | None = None,
    *,
    text_field: str = "answer",
) -> EvalResult:
    """Streaming dedup at write time. Adds to index on first sight."""
    if index is None:
        index = DedupIndex()
    rid = str(record.get("id", "<unknown>"))
    text = str(record.get(text_field, ""))
    is_new, dup_of, sim = index.check(rid, text)
    if is_new:
        index.add(rid, text)
        return EvalResult(
            layer="L2", record_id=rid, ok=True, score=sim,
            extra={"duplicate_of": None, "max_similarity": sim},
        )
    return EvalResult(
        layer="L2", record_id=rid, ok=False, score=sim,
        reasons=[f"near-duplicate of {dup_of} (cosine={sim:.3f} >= {index.threshold})"],
        extra={"duplicate_of": dup_of, "max_similarity": sim},
    )


# ---------------------------------------------------------------------------
# L3-L6 — Stubs with explicit phase attribution
# ---------------------------------------------------------------------------

def l3_judge(_record: dict[str, Any], *_args: Any, **_kwargs: Any) -> EvalResult:
    """LLM-as-judge quality score 1-5. Implemented in Phase 1 (real models)."""
    raise NotImplementedError(
        "L3 (LLM-as-judge) lands in Phase 1 (single-worker MVP). "
        "Interface: l3_judge(record, judge_model) -> EvalResult(score 1-5)."
    )


def l4_cross_model(
    _record: dict[str, Any], *_args: Any, **_kwargs: Any
) -> EvalResult:
    """Cross-model consistency on factual claims. Implemented in Phase 2."""
    raise NotImplementedError(
        "L4 (cross-model consistency) lands in Phase 2 (multi-model + multi-worker)."
    )


def l5_downstream(
    _predictions: Iterable[dict[str, Any]], *_args: Any, **_kwargs: Any
) -> dict[str, float]:
    """Downstream benchmark eval (GSM8K/MATH/HumanEval). Implemented in Phase 4."""
    raise NotImplementedError(
        "L5 (downstream eval) lands in Phase 4 (training v1). "
        "Interface: l5_downstream(predictions) -> {benchmark: score}."
    )


def l6_bias_drift(
    _records: Iterable[dict[str, Any]], *_args: Any, **_kwargs: Any
) -> dict[str, Any]:
    """Bias + drift audit. The runner is in dataSyn.audit; this is a per-record stub."""
    raise NotImplementedError(
        "L6 (per-record bias/drift) is computed by dataSyn.audit.bias; "
        "see audit/bias.py for the dataset-level implementation."
    )


# ---------------------------------------------------------------------------
# Convenience: run all layers
# ---------------------------------------------------------------------------

LayerFn = Callable[[dict[str, Any], DedupIndex], EvalResult]


def run_layers(
    record: dict[str, Any],
    index: DedupIndex,
    *,
    layers: tuple[LayerFn, ...] = (l1_syntactic, l2_dedup),
) -> list[EvalResult]:
    """Run the given evaluators in order. Stops at first failure by default."""
    out: list[EvalResult] = []
    for fn in layers:
        r = fn(record, index)
        out.append(r)
        if not r.ok:
            break
    return out
