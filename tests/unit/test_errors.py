"""Unit tests for dataSyn.errors (typed error taxonomy)."""

from __future__ import annotations

import pytest

from dataSyn.errors import (
    CircuitOpenError,
    DataSynError,
    ErrorClass,
    FatalError,
    LicenseError,
    ModelUnavailableError,
    PoisonedError,
    QuotaError,
    SchemaError,
    TransientError,
)

pytestmark = pytest.mark.unit


def test_base_error_class() -> None:
    e = DataSynError("boom", context={"a": 1})
    assert e.error_class == ErrorClass.FATAL
    assert not e.retryable
    d = e.to_dict()
    assert d["message"] == "boom"
    assert d["error_class"] == "FATAL"
    assert d["context"] == {"a": 1}
    assert d["type"] == "DataSynError"


def test_transient_is_retryable() -> None:
    e = TransientError("net")
    assert e.error_class == ErrorClass.TRANSIENT_NET
    assert e.retryable


def test_quota_is_retryable() -> None:
    e = QuotaError("429")
    assert e.error_class == ErrorClass.TRANSIENT_QUOTA
    assert e.retryable


def test_schema_is_permanent() -> None:
    e = SchemaError("bad json")
    assert e.error_class == ErrorClass.PERMANENT_SCHEMA
    assert not e.retryable


def test_license_is_permanent() -> None:
    e = LicenseError("denied")
    assert e.error_class == ErrorClass.PERMANENT_LICENSE
    assert not e.retryable


def test_model_unavailable_is_permanent() -> None:
    e = ModelUnavailableError("missing")
    assert e.error_class == ErrorClass.PERMANENT_MODEL
    assert not e.retryable


def test_poisoned_is_permanent() -> None:
    e = PoisonedError("bad")
    assert e.error_class == ErrorClass.POISONED
    assert not e.retryable


def test_circuit_open_is_retryable() -> None:
    e = CircuitOpenError("open")
    assert e.error_class == ErrorClass.TRANSIENT_QUOTA
    assert e.retryable


def test_fatal_is_permanent() -> None:
    e = FatalError("config")
    assert e.error_class == ErrorClass.FATAL
    assert not e.retryable


def test_all_errors_subclass_base() -> None:
    for cls in (TransientError, QuotaError, SchemaError, LicenseError,
                ModelUnavailableError, PoisonedError, CircuitOpenError, FatalError):
        assert issubclass(cls, DataSynError)
