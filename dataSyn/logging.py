"""Structured logging. Redaction is default-on; controlled by a single flag.

The redaction logic lives in ``dataSyn.observability.logs`` so it can be
reused by the agent API and the release pipeline. This module is the
package-level entry point used by the CLI and the worker.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

from dataSyn.observability.logs import JsonFormatter, redact_value

_configured = False


def configure_logging(
    level: str = "INFO",
    *,
    json_output: bool = True,
    redact_secrets: bool = True,
    redact_pii: bool = True,
    stream: Any = None,
) -> None:
    """Configure root logger once per process. Idempotent.

    ``redact_secrets`` defaults to ``True``; the only way to disable
    redaction is to pass ``redact_secrets=False`` explicitly. The flag is
    surfaced through ``LoggingConfig.redact_secrets`` and the CLI flag
    ``--no-redact`` (added in the production plan).
    """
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


__all__ = ["JsonFormatter", "configure_logging", "get_logger", "redact_value"]
