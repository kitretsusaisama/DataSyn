"""Unit tests for dataSyn.storage.fake (in-memory backend)."""

from __future__ import annotations

import time

import pytest

from dataSyn.storage.base import Storage
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_satisfies_storage_protocol() -> None:
    s = FakeStorage()
    assert isinstance(s, Storage)


def test_put_get_roundtrip() -> None:
    s = FakeStorage()
    s.put("a", b"hello")
    assert s.get("a") == b"hello"


def test_get_missing_returns_none() -> None:
    assert FakeStorage().get("nope") is None


def test_put_if_absent_is_atomic() -> None:
    s = FakeStorage()
    assert s.put_if_absent("k", b"1") is True
    assert s.put_if_absent("k", b"2") is False
    assert s.get("k") == b"1"


def test_delete_removes() -> None:
    s = FakeStorage()
    s.put("k", b"v")
    assert s.delete("k") is True
    assert s.delete("k") is False
    assert s.get("k") is None


def test_list_filters_by_prefix_and_sorts() -> None:
    s = FakeStorage()
    s.put("a/x", b"1")
    s.put("a/y", b"2")
    s.put("b/z", b"3")
    assert list(s.list("a/")) == ["a/x", "a/y"]
    assert list(s.list("")) == ["a/x", "a/y", "b/z"]


def test_lock_acquire_release() -> None:
    s = FakeStorage()
    assert s.put_lock("k", "a", 60) is True
    assert s.put_lock("k", "b", 60) is False
    assert s.release_lock("k", "b") is False
    assert s.release_lock("k", "a") is True
    assert s.put_lock("k", "b", 60) is True


def test_lock_ttl_expires() -> None:
    s = FakeStorage()
    assert s.put_lock("k", "a", 1) is True
    time.sleep(1.1)
    # Expired → b can take.
    assert s.put_lock("k", "b", 1) is True


def test_lock_zero_ttl_rejected() -> None:
    s = FakeStorage()
    with pytest.raises(ValueError):
        s.put_lock("k", "a", 0)
    with pytest.raises(ValueError):
        s.put_lock("k", "a", -1)


def test_lock_renew() -> None:
    s = FakeStorage()
    s.put_lock("k", "a", 60)
    # Same owner can renew.
    assert s.put_lock("k", "a", 90) is True
    assert s.lock_held_by("k") == "a"


def test_contains_and_len() -> None:
    s = FakeStorage()
    assert len(s) == 0
    s.put("a", b"1")
    s.put("b", b"2")
    assert len(s) == 2
    assert "a" in s
    assert "z" not in s
