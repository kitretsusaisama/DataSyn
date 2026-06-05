"""Structured logging with PII and secret redaction. stdlib-based."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from dataSyn.utils.redaction import redact

_RESERVED_LOGRECORD_KEYS = frozenset({
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "message", "module", "msecs", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info", "thread",
    "threadName", "taskName",
})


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
            payload[key] = value
        return json.dumps(payload, default=str, ensure_ascii=False)


_configured = False


def configure_logging(
    level: str = "INFO",
    *,
    json_output: bool = True,
    redact_secrets: bool = True,
    redact_pii: bool = True,
    stream: Any = None,
) -> None:
    """Configure root logger once per process. Idempotent."""
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(stream or sys.stderr)
    if json_output:
        handler.setFormatter(JsonFormatter(redact_secrets=redact_secrets, redact_pii=redact_pii))
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring default JSON logging on first use."""
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
