"""Property-based tests for dataSyn.eval.layers.DedupIndex."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dataSyn.eval.layers import DedupIndex

# Strategy: list of (id, text) pairs with UNIQUE texts.
# We make texts unique so that "first sight is always unique" can hold.
ops = st.lists(
    st.tuples(
        st.text(min_size=1, max_size=8, alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z"))),
        st.text(min_size=4, max_size=64),
    ),
    min_size=1,
    max_size=30,
    unique_by=lambda pair: pair[1],
)


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(operations=ops)
def test_first_seen_text_is_always_unique(operations) -> None:
    """For unique texts, every first sight is new."""
    idx = DedupIndex()
    for rid, text in operations:
        is_new, _, _ = idx.check(rid, text)
        assert is_new, f"first sight of {text!r} should be new"
        idx.add(rid, text)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(operations=ops)
def test_index_size_matches_unique_texts(operations) -> None:
    """The index grows by exactly 1 per unique text added."""
    idx = DedupIndex()
    for rid, text in operations:
        idx.add(rid, text)
    assert len(idx) == len(operations)
