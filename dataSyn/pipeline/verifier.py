"""Final verifier: schema, length, repetition, placeholders, and license.

The verifier runs last in the pipeline. It checks that the answer is:

- non-empty and at least ``min_answer_chars`` long,
- free of placeholder text (``...``, ``TODO``, ``<|...|>``),
- free of repeated n-grams above ``max_repeat_ngram``,
- tied to a record whose license is in the release allowlist.

The verifier is deterministic and pure; it never calls a model.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from dataSyn.errors import SchemaError
from dataSyn.models_schemas import License, Record


_PLACEHOLDER_PATTERNS = (
    re.compile(r"\.\.\."),
    re.compile(r"\bTODO\b", re.IGNORECASE),
    re.compile(r"<\|.*?\|>"),
)


def verify(
    candidate: dict[str, Any],
    *,
    min_answer_chars: int = 20,
    max_repeat_ngram: int = 3,
    license_allowlist: list[str] | None = None,
) -> list[str]:
    """Return a list of human-readable reasons. Empty list = pass."""
    reasons: list[str] = []
    ans = candidate.get("answer", "") or ""
    if not isinstance(ans, str):
        reasons.append("answer is not a string")
    else:
        if len(ans) < min_answer_chars:
            reasons.append(f"answer too short ({len(ans)} < {min_answer_chars})")
        for pat in _PLACEHOLDER_PATTERNS:
            if pat.search(ans):
                reasons.append(f"answer contains placeholder pattern {pat.pattern!r}")
        if max_repeat_ngram >= 2:
            toks = ans.split()
            if len(toks) >= max_repeat_ngram * 2:
                ngrams = [tuple(toks[i:i + max_repeat_ngram]) for i in range(len(toks) - max_repeat_ngram + 1)]
                counts = Counter(ngrams)
                top, top_n = counts.most_common(1)[0] if counts else (None, 0)
                if top_n > 1:
                    reasons.append(f"answer has repeating n-gram {top!r} (x{top_n})")
    if license_allowlist is not None:
        lic = candidate.get("license", {})
        spdx = lic.get("spdx_id") if isinstance(lic, dict) else None
        if spdx not in license_allowlist:
            reasons.append(f"license {spdx!r} not in allowlist")
    return reasons


def verify_strict(candidate: dict[str, Any]) -> Record:
    """Validate the candidate against the strict ``Record`` schema.

    Raises ``SchemaError`` on any failure. Use this at the I/O boundary so
    every persisted record is guaranteed to be a valid ``Record``.
    """
    try:
        return Record.model_validate(candidate)
    except Exception as exc:
        from pydantic import ValidationError
        if isinstance(exc, ValidationError):
            raise SchemaError.from_validation(exc, model="Record") from exc
        raise


__all__ = ["verify", "verify_strict"]
