"""Heuristic validation rules: length, repetition, placeholders, encoding."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_PLACEHOLDER_RE = re.compile(
    r"(?i)\b("
    r"lorem ipsum|placeholder|todo\b|tbd\b|fixme\b|xxx\b|"
    r"i don'?t know|i cannot|i can'?t help|sorry,?\s+i\s+can'?t"
    r")\b"
)

_RE_NON_PRINTABLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


@dataclass(frozen=True)
class RuleConfig:
    min_answer_chars: int = 20
    max_repeat_ngram: int = 3
    reject_placeholders: bool = True


def _ngrams(text: str, n: int) -> Iterable[str]:
    tokens = text.split()
    if len(tokens) < n:
        return
    for i in range(len(tokens) - n + 1):
        yield " ".join(tokens[i : i + n])


def has_excessive_repetition(text: str, n: int) -> bool:
    """True if any n-gram appears more than 3 times."""
    if n < 1:
        return False
    counts: dict[str, int] = {}
    for g in _ngrams(text, n):
        counts[g] = counts.get(g, 0) + 1
        if counts[g] > 3:
            return True
    return False


def is_placeholder(text: str) -> bool:
    return bool(_PLACEHOLDER_RE.search(text))


def is_non_printable(text: str) -> bool:
    return bool(_RE_NON_PRINTABLE.search(text))


def check_too_short(answer: str, *, min_chars: int) -> bool:
    return len(answer.strip()) < min_chars


def validate_text(
    text: str,
    *,
    config: RuleConfig,
    role: str = "answer",
) -> tuple[bool, str]:
    """Return (ok, reason). reason is empty if ok."""
    if not text:
        return False, f"{role}: empty"
    if is_non_printable(text):
        return False, f"{role}: non-printable characters"
    if check_too_short(text, min_chars=config.min_answer_chars):
        return False, f"{role}: too short (< {config.min_answer_chars} chars)"
    if has_excessive_repetition(text, n=config.max_repeat_ngram):
        return False, f"{role}: excessive n-gram repetition (n={config.max_repeat_ngram})"
    if config.reject_placeholders and is_placeholder(text):
        return False, f"{role}: placeholder text"
    return True, ""
