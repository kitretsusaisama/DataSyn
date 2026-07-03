"""Per-worker registry. Live inventory for `dataSyn status`.

Each worker writes a small JSON document at ``workers/{worker_id}/state.json``
inside the configured storage. The document is CAS-protected so two workers
that accidentally share an id cannot corrupt each other. ``heartbeat``
refreshes a ``lease_expires_at`` field, and ``list_active`` returns only
workers whose lease has not expired.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from dataSyn.cas import VersionedStore
from dataSyn.control_plane import get_state as _get_control_state
from dataSyn.storage.base import Storage
from dataSyn.utils.time import monotonic_s, now_iso

REGISTRY_PREFIX = "workers"


def _key(worker_id: str) -> str:
    return f"{REGISTRY_PREFIX}/{worker_id}/state.json"


@dataclass
class WorkerSnapshot:
    worker_id: str
    pid: int
    started_at: str
    last_heartbeat: str
    lease_expires_at: str
    current_batch: str = ""
    records_done: int = 0
    records_emitted: int = 0
    control_state: str = "RUN"
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _RegistryDoc:
    worker_id: str
    pid: int
    started_at: str
    last_heartbeat: str
    lease_expires_at: str
    current_batch: str = ""
    records_done: int = 0
    records_emitted: int = 0
    # Serialized as a plain dict; dataclass is a convenient carrier.

    def to_value(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_value(cls, d: dict[str, Any]) -> _RegistryDoc:
        return cls(
            worker_id=str(d.get("worker_id", "")),
            pid=int(d.get("pid", 0)),
            started_at=str(d.get("started_at", "")),
            last_heartbeat=str(d.get("last_heartbeat", "")),
            lease_expires_at=str(d.get("lease_expires_at", "")),
            current_batch=str(d.get("current_batch", "")),
            records_done=int(d.get("records_done", 0)),
            records_emitted=int(d.get("records_emitted", 0)),
        )


class WorkerRegistry:
    """Live registry of running workers backed by a Storage backend."""

    def __init__(
        self,
        storage: Storage,
        *,
        lease_s: int = 60,
        stale_after_s: int = 180,
    ) -> None:
        self._storage = storage
        self._lease_s = lease_s
        self._stale_after_s = stale_after_s

    @property
    def lease_s(self) -> int:
        return self._lease_s

    def _store(self, worker_id: str) -> VersionedStore:
        return VersionedStore(self._storage, _key(worker_id))

    def register(
        self,
        worker_id: str,
        *,
        now: datetime | None = None,
    ) -> WorkerSnapshot:
        """Add a worker to the registry. Idempotent for the same id: the
        latest call wins via CAS, so a crashed worker that re-registers
        does not leave a stale document behind.
        """
        now_dt = now or _utcnow()
        now_iso = now_dt.isoformat().replace("+00:00", "Z")
        lease_iso = (now_dt + _seconds(self._lease_s)).isoformat().replace("+00:00", "Z")
        value = {
            "worker_id": worker_id,
            "pid": os.getpid(),
            "started_at": now_iso,
            "last_heartbeat": now_iso,
            "lease_expires_at": lease_iso,
            "current_batch": "",
            "records_done": 0,
            "records_emitted": 0,
        }
        store = self._store(worker_id)
        snap = store.get()
        if snap is None:
            result = store.set_initial(value)
        else:
            result = store.compare_and_set(snap.version, value)
        return self._to_snapshot(result.value, status="active")

    def heartbeat(
        self,
        worker_id: str,
        *,
        current_batch: str = "",
        records_done: int | None = None,
        records_emitted: int | None = None,
        now: datetime | None = None,
        status: str | None = None,
    ) -> WorkerSnapshot | None:
        """Refresh lease. Returns None if the worker is not registered."""
        now_dt = now or _utcnow()
        now_iso = now_dt.isoformat().replace("+00:00", "Z")
        lease_iso = (now_dt + _seconds(self._lease_s)).isoformat().replace("+00:00", "Z")
        store = self._store(worker_id)
        snap = store.get()
        if snap is None:
            return None
        cur = _RegistryDoc.from_value(snap.value)
        new_value: dict[str, Any] = cur.to_value()
        new_value["last_heartbeat"] = now_iso
        new_value["lease_expires_at"] = lease_iso
        if current_batch:
            new_value["current_batch"] = current_batch
        if records_done is not None:
            new_value["records_done"] = int(records_done)
        if records_emitted is not None:
            new_value["records_emitted"] = int(records_emitted)
        result = store.compare_and_set(snap.version, new_value)
        return self._to_snapshot(result.value, status=status or "active")

    def unregister(self, worker_id: str) -> bool:
        """Remove a worker from the registry. Idempotent."""
        key = _key(worker_id)
        return self._storage.delete(key)

    def get(self, worker_id: str) -> WorkerSnapshot | None:
        store = self._store(worker_id)
        snap = store.get()
        if snap is None:
            return None
        return self._to_snapshot(snap.value, status="active")

    def list_active(
        self,
        *,
        now: datetime | None = None,
    ) -> list[WorkerSnapshot]:
        """List all registered workers whose lease is fresh.

        Workers whose lease is older than ``stale_after_s`` are reported as
        ``status='stale'`` (and still returned, so an operator can see them)
        but the caller can filter on ``status == 'active'`` if needed.
        """
        now_dt = now or _utcnow()
        out: list[WorkerSnapshot] = []
        for key in self._storage.list(REGISTRY_PREFIX + "/"):
            snap = self._read_by_key(key)
            if snap is None:
                continue
            if not snap.lease_expires_at:
                out.append(snap)
                continue
            try:
                expiry = datetime.fromisoformat(snap.lease_expires_at.replace("Z", "+00:00"))
            except ValueError:
                out.append(snap)
                continue
            if expiry < now_dt - _seconds(self._stale_after_s):
                snap.status = "stale"
            else:
                snap.status = "active"
            # Annotate with current control state.
            try:
                snap.control_state = _get_control_state(self._storage).state.value
            except Exception:
                snap.control_state = ""
            out.append(snap)
        out.sort(key=lambda s: s.worker_id)
        return out

    # -- helpers --

    def _read_by_key(self, key: str) -> WorkerSnapshot | None:
        # The doc was written through VersionedStore, which wraps the value
        # in a {"value": ..., "version": ...} envelope. Use the same store
        # so we get the inner dict back.
        store = VersionedStore(self._storage, key)
        snap = store.get()
        if snap is None:
            return None
        return self._to_snapshot(snap.value, status="active")

    def _to_snapshot(self, value: dict[str, Any], *, status: str) -> WorkerSnapshot:
        return WorkerSnapshot(
            worker_id=str(value.get("worker_id", "")),
            pid=int(value.get("pid", 0)),
            started_at=str(value.get("started_at", "")),
            last_heartbeat=str(value.get("last_heartbeat", "")),
            lease_expires_at=str(value.get("lease_expires_at", "")),
            current_batch=str(value.get("current_batch", "")),
            records_done=int(value.get("records_done", 0)),
            records_emitted=int(value.get("records_emitted", 0)),
            control_state="",
            status=status,
        )


def _utcnow() -> datetime:
    from datetime import UTC, datetime
    return datetime.now(UTC)


def _seconds(n: int):
    from datetime import timedelta
    return timedelta(seconds=n)


__all__ = ["WorkerRegistry", "WorkerSnapshot"]
