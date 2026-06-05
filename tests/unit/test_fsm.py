"""Unit tests for dataSyn.fsm (manifest state machine)."""

from __future__ import annotations

import pytest

from dataSyn.fsm import (
    ALLOWED_BATCH_TRANSITIONS,
    BatchState,
    ControlState,
    can_control_transition,
    can_transition,
    is_terminal,
    transition,
)

pytestmark = pytest.mark.unit


def test_legal_transitions() -> None:
    assert can_transition(BatchState.PENDING, BatchState.CLAIMED)
    assert can_transition(BatchState.CLAIMED, BatchState.RUNNING)
    assert can_transition(BatchState.RUNNING, BatchState.DONE)
    assert can_transition(BatchState.RUNNING, BatchState.FAILED)
    assert can_transition(BatchState.FAILED, BatchState.PENDING)


def test_illegal_transitions_rejected() -> None:
    assert not can_transition(BatchState.PENDING, BatchState.RUNNING)
    assert not can_transition(BatchState.PENDING, BatchState.DONE)
    assert not can_transition(BatchState.DONE, BatchState.PENDING)
    assert not can_transition(BatchState.DONE, BatchState.RUNNING)
    assert not can_transition(BatchState.RUNNING, BatchState.CLAIMED)


def test_terminal_states() -> None:
    assert is_terminal(BatchState.DONE)
    assert is_terminal(BatchState.POISONED)
    assert not is_terminal(BatchState.PENDING)
    assert not is_terminal(BatchState.RUNNING)


def test_transition_returns_dst() -> None:
    assert transition(BatchState.PENDING, BatchState.CLAIMED) == BatchState.CLAIMED


def test_transition_raises_on_illegal() -> None:
    with pytest.raises(ValueError, match="Illegal batch transition"):
        transition(BatchState.DONE, BatchState.PENDING)


def test_all_transitions_in_set_are_legal() -> None:
    """Sanity: every entry in ALLOWED_BATCH_TRANSITIONS must pass can_transition."""
    for s, d in ALLOWED_BATCH_TRANSITIONS:
        assert can_transition(s, d), f"{s}->{d} should be legal"


def test_control_state_transitions_are_widely_allowed() -> None:
    assert can_control_transition(ControlState.RUN, ControlState.PAUSE)
    assert can_control_transition(ControlState.PAUSE, ControlState.RUN)
    assert can_control_transition(ControlState.RUN, ControlState.DRAIN)
    assert can_control_transition(ControlState.DRAIN, ControlState.RUN)
