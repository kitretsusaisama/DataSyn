"""Structured logging with secret + PII redaction.

The ``JsonFormatter`` walks every value in a log record and runs the
``redact`` helper (from ``dataSyn.utils.redaction``) on every string. The
redaction rules are config-driven via ``configs/secrets.yaml``
``redact_keys`` and the default redaction set (env-var-style keys,
bearer tokens, etc.).

The redaction hook is default-on in the package root logging
(``dataSyn.logging``); the only switch is the ``redact_secrets: bool`` flag
in ``LoggingConfig`` / the ``configure_logging`` call.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from dataSyn.utils.redaction import redact

_RESERVED_LOGRECORD_KEYS = frozenset({
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "message", "module", "msecs", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info", "thread",
    "threadName", "taskName",
})

# Patterns that look like secrets; redacted by default even if the caller
# forgot to register the key.
_DEFAULT_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),  # HF token
    re.compile(r"sk-[A-Za-z0-9]{20,}"),  # OpenAI key
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),  # GitHub PAT
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}"),
)


def redact_value(value: Any, *, secrets: bool = True, pii: bool = True) -> Any:
    """Redact a value's string content; recurse into dicts and lists."""
    if isinstance(value, str):
        out = value
        if secrets:
            for pat in _DEFAULT_VALUE_PATTERNS:
                out = pat.sub("[REDACTED]", out)
            out = redact(out, secrets=True, pii=pii)
        return out
    if isinstance(value, dict):
        return {k: redact_value(v, secrets=secrets, pii=pii) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        redacted = [redact_value(v, secrets=secrets, pii=pii) for v in value]
        return type(value)(redacted)
    return value


class JsonFormatter(logging.Formatter):
    """JSON log formatter with redaction."""

    def __init__(self, *, redact_secrets: bool = True, redact_pii: bool = True) -> None:
        super().__init__()
        self.redact_secrets = redact_secrets
        self.redact_pii = redact_pii

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if self.redact_secrets or self.redact_pii:
            msg = redact(msg, secrets=self.redact_secrets, pii=self.redact_pii)
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": msg,
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key in _RESERVED_LOGRECORD_KEYS or key.startswith("_"):
                continue
            if isinstance(value, str) and (self.redact_secrets or self.redact_pii):
                value = redact(value, secrets=self.redact_secrets, pii=self.redact_pii)
            elif isinstance(value, (dict, list, tuple)) and (self.redact_secrets or self.redact_pii):
                value = redact_value(value, secrets=self.redact_secrets, pii=self.redact_pii)
            payload[key] = value
        return json.dumps(payload, default=str, ensure_ascii=False)


__all__ = ["JsonFormatter", "redact_value"]
