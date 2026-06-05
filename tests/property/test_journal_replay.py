"""Property-based tests for dataSyn.journal (replay convergence)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dataSyn.journal import LocalJournal, make_entry

# Strategy: a list of (record_id, batch_id) tuples.
ops = st.lists(
    st.tuples(
        st.text(min_size=1, max_size=12, alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z"))),
        st.text(min_size=1, max_size=8, alphabet=st.characters(min_codepoint=ord("0"), max_codepoint=ord("9"))),
    ),
    min_size=0,
    max_size=50,
)


def _fresh_journal() -> LocalJournal:
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    os.unlink(path)  # we just need a unique path; LocalJournal will create it
    return LocalJournal(Path(path))


_SUPPRESS = [HealthCheck.too_slow, HealthCheck.function_scoped_fixture]


@settings(max_examples=30, deadline=None, suppress_health_check=_SUPPRESS)
@given(operations=ops)
def test_replay_returns_all_appended_entries_in_order(operations) -> None:
    j = _fresh_journal()
    expected_ids: list[str] = []
    for rid, bid in operations:
        entry = make_entry(record_id=rid, batch_id=bid, payload=rid.encode("utf-8"))
        j.append(entry)
        expected_ids.append(rid)
    replayed = [e.record_id for e in j.replay()]
    assert replayed == expected_ids


@settings(max_examples=20, deadline=None, suppress_health_check=_SUPPRESS)
@given(operations=ops)
def test_mark_written_makes_record_pending_false(operations) -> None:
    j = _fresh_journal()
    seen: set[str] = set()
    for rid, bid in operations:
        j.append(make_entry(record_id=rid, batch_id=bid, payload=b"x"))
        seen.add(rid)
    for rid in seen:
        j.mark_written(rid)
    pending_ids = {e.record_id for e in j.pending()}
    assert pending_ids == set()


@settings(max_examples=20, deadline=None, suppress_health_check=_SUPPRESS)
@given(operations=ops)
def test_compact_never_removes_unwritten_entries(operations) -> None:
    j = _fresh_journal()
    written: set[str] = set()
    for i, (rid, bid) in enumerate(operations):
        j.append(make_entry(record_id=rid, batch_id=bid, payload=b"x"))
        if i % 3 == 0:
            j.mark_written(rid)
            written.add(rid)
    j.compact()
    remaining = {e.record_id for e in j.replay()}
    # Every written entry must remain.
    assert written.issubset(remaining)
    seen = {rid for rid, _ in operations}
    not_written = seen - written
    if not not_written:
        return
    for rid in not_written:
        if rid in remaining:
            continue
        # If a never-written rid is gone, a 'written' entry with the same rid must exist
        # (which is what compact removes).
        assert rid in written
