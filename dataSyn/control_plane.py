"""Control plane: RUN / PAUSE / DRAIN. Bounded stop within one record (G6)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum

from dataSyn.cas import VersionedStore
from dataSyn.fsm import ControlState, can_control_transition
from dataSyn.storage.base import Storage
from dataSyn.utils.time import now_iso

CONTROL_KEY = "control/state.json"
MAX_CAS_RETRIES = 8
RETRY_BACKOFF_S = 0.05


@dataclass(frozen=True)
class ControlSnapshot:
    state: ControlState
    version: int
    updated_at: str
    updated_by: str
    reason: str


def _read_snapshot(store: VersionedStore) -> ControlSnapshot:
    vv = store.get()
    if vv is None:
        return ControlSnapshot(
            state=ControlState.RUN, version=0, updated_at="", updated_by="", reason=""
        )
    v = vv.value
    state_value = v.get("state", "RUN")
    try:
        state = ControlState(state_value)
    except ValueError:
        state = ControlState.RUN
    return ControlSnapshot(
        state=state,
        version=vv.version,
        updated_at=str(v.get("updated_at", "")),
        updated_by=str(v.get("updated_by", "")),
        reason=str(v.get("reason", "")),
    )


def set_state(
    storage: Storage,
    new_state: ControlState,
    *,
    updated_by: str,
    reason: str = "",
) -> ControlSnapshot:
    """Atomically transition the control state. CAS-conflict-safe with bounded retries."""
    store = VersionedStore(storage, CONTROL_KEY)
    for attempt in range(MAX_CAS_RETRIES):
        snap = _read_snapshot(store)
        if snap.state == new_state:
            return snap
        if not can_control_transition(snap.state, new_state):
            raise ValueError(f"Illegal control transition: {snap.state.value} -> {new_state.value}")
        value = {
            "state": new_state.value,
            "updated_at": now_iso(),
            "updated_by": updated_by,
            "reason": reason,
        }
        try:
            result = store.compare_and_set(snap.version, value)
        except Exception:
            time.sleep(RETRY_BACKOFF_S * (2 ** attempt))
            continue
        return ControlSnapshot(
            state=new_state,
            version=result.version,
            updated_at=value["updated_at"],
            updated_by=updated_by,
            reason=reason,
        )
    raise RuntimeError("control plane CAS exhausted retries")


def get_state(storage: Storage) -> ControlSnapshot:
    store = VersionedStore(storage, CONTROL_KEY)
    return _read_snapshot(store)


class ShouldStop(Enum):
    CONTINUE = "CONTINUE"
    PAUSE = "PAUSE"
    DRAIN = "DRAIN"


class ControlPoller:
    """Polls the control state at a configurable interval.

    Workers should call `check()` at safe points (between records).
    PAUSE → caller idles. DRAIN → caller exits cleanly.
    """

    def __init__(self, storage: Storage, *, poll_interval_s: float = 5.0) -> None:
        self._storage = storage
        self._poll_interval_s = poll_interval_s
        self._last_check = 0.0
        self._cached: ControlSnapshot | None = None
        self._lock = threading.Lock()

    def current(self) -> ControlSnapshot:
        with self._lock:
            now = time.monotonic()
            if self._cached is None or (now - self._last_check) > self._poll_interval_s:
                self._cached = get_state(self._storage)
                self._last_check = now
            return self._cached

    def check(self) -> ShouldStop:
        snap = self.current()
        if snap.state == ControlState.PAUSE:
            return ShouldStop.PAUSE
        if snap.state == ControlState.DRAIN:
            return ShouldStop.DRAIN
        return ShouldStop.CONTINUE

    def invalidate(self) -> None:
        with self._lock:
            self._cached = None
            self._last_check = 0.0
