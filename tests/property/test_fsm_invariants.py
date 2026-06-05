"""Property-based tests for dataSyn.fsm (FSM invariants)."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from dataSyn.fsm import (
    ALLOWED_BATCH_TRANSITIONS,
    BatchState,
    can_transition,
    is_terminal,
    transition,
)

# Strategy: all 6 BatchState values.
states = st.sampled_from(list(BatchState))


@given(src=states, dst=states)
@settings(max_examples=200)
def test_can_transition_matches_allow_set(src: BatchState, dst: BatchState) -> None:
    expected = (src, dst) in ALLOWED_BATCH_TRANSITIONS
    assert can_transition(src, dst) == expected


@given(src=states, dst=states)
@settings(max_examples=200)
def test_transition_never_silently_succeeds_on_illegal(src: BatchState, dst: BatchState) -> None:
    if (src, dst) in ALLOWED_BATCH_TRANSITIONS:
        assert transition(src, dst) == dst
    else:
        try:
            transition(src, dst)
        except ValueError:
            return
        raise AssertionError(f"transition({src}, {dst}) should have raised")


@given(state=states)
@settings(max_examples=100)
def test_terminal_states_have_no_outgoing_transitions_to_non_terminal(state: BatchState) -> None:
    if not is_terminal(state):
        return
    for dst in BatchState:
        if dst in (BatchState.DONE, BatchState.POISONED):
            continue
        # From a terminal state, every other transition must be illegal.
        if (state, dst) in ALLOWED_BATCH_TRANSITIONS:
            raise AssertionError(f"terminal {state} should not transition to {dst}")
