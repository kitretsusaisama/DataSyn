"""Manifest finite-state machine. No skipped states."""

from __future__ import annotations

from enum import Enum


class BatchState(str, Enum):
    PENDING = "PENDING"
    CLAIMED = "CLAIMED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    POISONED = "POISONED"


class ControlState(str, Enum):
    RUN = "RUN"
    PAUSE = "PAUSE"
    DRAIN = "DRAIN"


ALLOWED_BATCH_TRANSITIONS: frozenset[tuple[BatchState, BatchState]] = frozenset({
    (BatchState.PENDING, BatchState.CLAIMED),
    (BatchState.PENDING, BatchState.POISONED),
    (BatchState.CLAIMED, BatchState.RUNNING),
    (BatchState.CLAIMED, BatchState.PENDING),
    (BatchState.CLAIMED, BatchState.POISONED),
    (BatchState.RUNNING, BatchState.DONE),
    (BatchState.RUNNING, BatchState.FAILED),
    (BatchState.RUNNING, BatchState.PENDING),
    (BatchState.RUNNING, BatchState.POISONED),
    (BatchState.FAILED, BatchState.PENDING),
    (BatchState.FAILED, BatchState.POISONED),
})

ALLOWED_CONTROL_TRANSITIONS: frozenset[tuple[ControlState, ControlState]] = frozenset({
    (ControlState.RUN, ControlState.PAUSE),
    (ControlState.PAUSE, ControlState.RUN),
    (ControlState.RUN, ControlState.DRAIN),
    (ControlState.PAUSE, ControlState.DRAIN),
    (ControlState.DRAIN, ControlState.RUN),
    (ControlState.DRAIN, ControlState.PAUSE),
})

TERMINAL_BATCH_STATES: frozenset[BatchState] = frozenset({BatchState.DONE, BatchState.POISONED})


def can_transition(src: BatchState, dst: BatchState) -> bool:
    return (src, dst) in ALLOWED_BATCH_TRANSITIONS


def transition(src: BatchState, dst: BatchState) -> BatchState:
    """Validate and return dst. Raises ValueError on illegal transition."""
    if not can_transition(src, dst):
        raise ValueError(f"Illegal batch transition: {src.value} -> {dst.value}")
    return dst


def can_control_transition(src: ControlState, dst: ControlState) -> bool:
    return (src, dst) in ALLOWED_CONTROL_TRANSITIONS


def is_terminal(state: BatchState) -> bool:
    return state in TERMINAL_BATCH_STATES
