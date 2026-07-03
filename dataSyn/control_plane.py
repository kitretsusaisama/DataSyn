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

class ShutdownEvent:
    """Process-wide cooperative shutdown flag.

    Signal handlers set this; the control poller treats it as DRAIN. Workers
    also wait on it directly when idling in PAUSE so SIGTERM does not have
    to outlast the pause interval.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str = ""
        self._lock = threading.Lock()

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self, *, reason: str = "") -> None:
        with self._lock:
            if not self._event.is_set():
                self._reason = reason or self._reason
            self._event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason


class ControlPoller:
    """Polls the control state at a configurable interval.

    Workers should call `check()` at safe points (between records).
    PAUSE → caller idles. DRAIN → caller exits cleanly.
    """

    def __init__(
        self,
        storage: Storage,
        *,
        poll_interval_s: float = 5.0,
        shutdown: ShutdownEvent | None = None,
    ) -> None:
        self._storage = storage
        self._poll_interval_s = poll_interval_s
        self._shutdown = shutdown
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
        # Shutdown (signal) takes precedence over stored state. Once set, the
        # caller treats every check as DRAIN and exits cleanly.
        if self._shutdown is not None and self._shutdown.is_set():
            return ShouldStop.DRAIN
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
