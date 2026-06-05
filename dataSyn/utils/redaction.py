"""PII and secret redaction. Used by logging and audit."""

from __future__ import annotations

import re

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|pwd)\s*[:=]\s*[\w\-]+"),
    re.compile(r"(?i)bearer\s+[\w\-\.]+"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
)

PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
)


def redact(text: str, *, secrets: bool = True, pii: bool = True) -> str:
    """Replace secrets and PII in `text` with redaction markers."""
    for pat in SECRET_PATTERNS:
        text = pat.sub("[REDACTED-SECRET]", text)
    if pii:
        for pat in PII_PATTERNS:
            text = pat.sub("[REDACTED-PII]", text)
    return text
