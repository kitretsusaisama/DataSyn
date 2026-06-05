"""Typed error taxonomy. No silent error swallowing (G10)."""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorClass(str, Enum):
    TRANSIENT_NET = "TRANSIENT_NET"
    TRANSIENT_QUOTA = "TRANSIENT_QUOTA"
    PERMANENT_SCHEMA = "PERMANENT_SCHEMA"
    PERMANENT_LICENSE = "PERMANENT_LICENSE"
    PERMANENT_MODEL = "PERMANENT_MODEL"
    POISONED = "POISONED"
    FATAL = "FATAL"


class DataSynError(Exception):
    """Base class for all dataSyn errors. Always carries an error_class and context."""

    error_class: ErrorClass = ErrorClass.FATAL
    retryable: bool = False

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context) if context else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_class": self.error_class.value,
            "retryable": self.retryable,
            "message": self.message,
            "context": self.context,
            "type": type(self).__name__,
        }


class TransientError(DataSynError):
    error_class = ErrorClass.TRANSIENT_NET
    retryable = True


class QuotaError(DataSynError):
    error_class = ErrorClass.TRANSIENT_QUOTA
    retryable = True


class SchemaError(DataSynError):
    error_class = ErrorClass.PERMANENT_SCHEMA
    retryable = False


class LicenseError(DataSynError):
    error_class = ErrorClass.PERMANENT_LICENSE
    retryable = False


class ModelUnavailableError(DataSynError):
    error_class = ErrorClass.PERMANENT_MODEL
    retryable = False


class PoisonedError(DataSynError):
    error_class = ErrorClass.POISONED
    retryable = False


class FatalError(DataSynError):
    error_class = ErrorClass.FATAL
    retryable = False


class CircuitOpenError(DataSynError):
    """Raised when a circuit breaker is open."""

    error_class = ErrorClass.TRANSIENT_QUOTA
    retryable = True
