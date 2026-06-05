"""Unit tests for dataSyn.journal (write-ahead journal)."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataSyn.journal import LocalJournal, make_entry

pytestmark = pytest.mark.unit


def test_append_and_replay(tmp_path: Path) -> None:
    p = tmp_path / "j.jsonl"
    j = LocalJournal(p)
    e1 = make_entry(record_id="r1", batch_id="b1", payload=b"a")
    e2 = make_entry(record_id="r2", batch_id="b1", payload=b"b")
    j.append(e1)
    j.append(e2)
    replayed = j.replay()
    assert [e.record_id for e in replayed] == ["r1", "r2"]
    assert all(e.status == "pending" for e in replayed)


def test_mark_written_updates_status(tmp_path: Path) -> None:
    p = tmp_path / "j.jsonl"
    j = LocalJournal(p)
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    assert j.pending()[0].status == "pending"
    j.mark_written("r1")
    assert j.pending() == []
    assert j.replay()[0].status == "written"


def test_mark_written_is_idempotent(tmp_path: Path) -> None:
    p = tmp_path / "j.jsonl"
    j = LocalJournal(p)
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    assert j.mark_written("r1") is True
    assert j.mark_written("r1") is False
    assert j.mark_written("nonexistent") is False


def test_compact_removes_resolved_pending(tmp_path: Path) -> None:
    """A 'pending' entry is removed if a 'written' entry for the same record_id exists later."""
    p = tmp_path / "j.jsonl"
    j = LocalJournal(p)
    # First, a successful write.
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    j.mark_written("r1")
    # Then a duplicate pending entry (e.g. on retry after crash).
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    # Confirm: now one written, one pending.
    assert len(j.replay()) == 2
    removed = j.compact()
    assert removed == 1
    remaining = j.replay()
    assert len(remaining) == 1
    assert remaining[0].status == "written"


def test_journal_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "j.jsonl"
    j = LocalJournal(nested)
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    assert nested.exists()


def test_mark_failed_captures_error(tmp_path: Path) -> None:
    p = tmp_path / "j.jsonl"
    j = LocalJournal(p)
    j.append(make_entry(record_id="r1", batch_id="b1", payload=b"a"))
    j.mark_failed("r1", error="boom")
    e = j.replay()[0]
    assert e.status == "failed"
    assert e.error == "boom"
