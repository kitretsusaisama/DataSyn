"""Manifest store. The source of truth for batch ownership.

A single JSON document on storage containing the batch list and their FSM states.
CAS-protected. The manifest is the only place a batch claim happens — there are
no file-flag locks, no separate lock files.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from dataSyn.cas import VersionedStore
from dataSyn.fsm import BatchState, is_terminal, transition
from dataSyn.storage.base import Storage
from dataSyn.utils.time import now_iso

MANIFEST_KEY = "manifest/v1.json"


@dataclass
class Batch:
    id: str
    state: BatchState = BatchState.PENDING
    owner: str = ""
    lease_expires_at: str = ""
    heartbeat_at: str = ""
    attempt: int = 0
    records_total: int = 0
    records_done: int = 0
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state.value,
            "owner": self.owner,
            "lease_expires_at": self.lease_expires_at,
            "heartbeat_at": self.heartbeat_at,
            "attempt": self.attempt,
            "records_total": self.records_total,
            "records_done": self.records_done,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Batch:
        return cls(
            id=str(d["id"]),
            state=BatchState(d.get("state", "PENDING")),
            owner=str(d.get("owner", "")),
            lease_expires_at=str(d.get("lease_expires_at", "")),
            heartbeat_at=str(d.get("heartbeat_at", "")),
            attempt=int(d.get("attempt", 0)),
            records_total=int(d.get("records_total", 0)),
            records_done=int(d.get("records_done", 0)),
            created_at=str(d.get("created_at", now_iso())),
            updated_at=str(d.get("updated_at", now_iso())),
            error=str(d.get("error", "")),
        )


@dataclass
class ManifestSnapshot:
    version: int
    batches: list[Batch]

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "batches": [b.to_dict() for b in self.batches]}


def _new_batch_id() -> str:
    return f"batch_{uuid.uuid4().hex[:12]}"


class Manifest:
    """CAS-protected batch manifest."""

    def __init__(self, storage: Storage) -> None:
        self._storage = storage
        self._store = VersionedStore(storage, MANIFEST_KEY)

    def _load(self) -> ManifestSnapshot:
        vv = self._store.get()
        if vv is None:
            return ManifestSnapshot(version=0, batches=[])
        raw = vv.value
        batches = [Batch.from_dict(b) for b in raw.get("batches", [])]
        return ManifestSnapshot(version=vv.version, batches=batches)

    def read(self) -> ManifestSnapshot:
        return self._load()

    def initialize(self, *, batch_ids: list[str] | None = None) -> ManifestSnapshot:
        """Create the manifest if absent. Idempotent: if present, returns current."""
        snap = self._load()
        if snap.batches:
            return snap
        ids = batch_ids or [_new_batch_id() for _ in range(4)]
        value = {
            "batches": [Batch(id=i).to_dict() for i in ids],
            "created_at": now_iso(),
        }
        result = self._store.set_initial(value)
        return ManifestSnapshot(version=result.version, batches=[Batch.from_dict(b) for b in result.value["batches"]])

    def add_batches(self, n: int) -> ManifestSnapshot:
        """Append N new PENDING batches to the manifest. CAS-conflict-safe."""
        for _ in range(8):
            snap = self._load()
            new_batches = [Batch(id=_new_batch_id()).to_dict() for _ in range(n)]
            value = {
                "batches": [b.to_dict() for b in snap.batches] + new_batches,
            }
            try:
                result = self._store.compare_and_set(snap.version, value)
            except Exception:
                continue
            return ManifestSnapshot(version=result.version, batches=[Batch.from_dict(b) for b in result.value["batches"]])
        raise RuntimeError("manifest CAS exhausted retries on add_batches")

    def _save(self, snap: ManifestSnapshot) -> ManifestSnapshot:
        value = {"batches": [b.to_dict() for b in snap.batches]}
        result = self._store.compare_and_set(snap.version, value)
        return ManifestSnapshot(version=result.version, batches=[Batch.from_dict(b) for b in result.value["batches"]])

    def claim(self, worker_id: str, *, lease_s: int, now: datetime | None = None) -> Batch | None:
        """Atomically claim a PENDING batch. Returns None if no claimable batch exists."""
        from datetime import UTC
        now = now or datetime.now(UTC)
        lease_iso = now_iso()
        snap = self._load()
        for i, b in enumerate(snap.batches):
            if b.state != BatchState.PENDING:
                continue
            new_b = Batch.from_dict(b.to_dict())
            new_b.state = transition(b.state, BatchState.CLAIMED)
            new_b.owner = worker_id
            from datetime import timedelta
            new_b.lease_expires_at = (now + timedelta(seconds=lease_s)).isoformat().replace("+00:00", "Z")
            new_b.attempt += 1
            new_b.updated_at = lease_iso
            snap.batches[i] = new_b
            try:
                new_snap = self._save(snap)
            except Exception:
                continue
            for nb in new_snap.batches:
                if nb.id == new_b.id:
                    return nb
        return None

    def heartbeat(self, batch_id: str, *, lease_s: int, records_done: int | None = None) -> bool:
        """Refresh lease for a running batch. Returns True if updated."""
        from datetime import UTC, timedelta
        now = datetime.now(UTC)
        snap = self._load()
        for i, b in enumerate(snap.batches):
            if b.id != batch_id:
                continue
            if b.state not in (BatchState.CLAIMED, BatchState.RUNNING):
                return False
            new_b = Batch.from_dict(b.to_dict())
            if new_b.state == BatchState.CLAIMED:
                new_b.state = transition(b.state, BatchState.RUNNING)
            new_b.lease_expires_at = (now + timedelta(seconds=lease_s)).isoformat().replace("+00:00", "Z")
            new_b.heartbeat_at = now_iso()
            if records_done is not None:
                new_b.records_done = records_done
            new_b.updated_at = new_b.heartbeat_at
            snap.batches[i] = new_b
            try:
                self._save(snap)
            except Exception:
                return False
            return True
        return False

    def complete(self, batch_id: str, *, records_total: int, records_done: int) -> bool:
        snap = self._load()
        for i, b in enumerate(snap.batches):
            if b.id != batch_id:
                continue
            if b.state != BatchState.RUNNING:
                return False
            new_b = Batch.from_dict(b.to_dict())
            new_b.state = transition(b.state, BatchState.DONE)
            new_b.records_total = records_total
            new_b.records_done = records_done
            new_b.updated_at = now_iso()
            snap.batches[i] = new_b
            try:
                self._save(snap)
            except Exception:
                return False
            return True
        return False

    def fail(self, batch_id: str, *, error: str) -> bool:
        snap = self._load()
        for i, b in enumerate(snap.batches):
            if b.id != batch_id:
                continue
            if b.state not in (BatchState.CLAIMED, BatchState.RUNNING):
                return False
            new_b = Batch.from_dict(b.to_dict())
            new_b.state = transition(b.state, BatchState.FAILED)
            new_b.error = error
            new_b.updated_at = now_iso()
            snap.batches[i] = new_b
            try:
                self._save(snap)
            except Exception:
                return False
            return True
        return False

    def reclaim_stale(self, *, now: datetime | None = None) -> list[Batch]:
        """Flip CLAIMED/RUNNING with expired lease back to PENDING. Returns affected batches."""
        from datetime import UTC
        now = now or datetime.now(UTC)
        snap = self._load()
        reclaimed: list[Batch] = []
        changed = False
        for i, b in enumerate(snap.batches):
            if b.state not in (BatchState.CLAIMED, BatchState.RUNNING):
                continue
            if not b.lease_expires_at:
                continue
            try:
                expiry = datetime.fromisoformat(b.lease_expires_at.replace("Z", "+00:00"))
            except ValueError:
                continue
            if expiry > now:
                continue
            new_b = Batch.from_dict(b.to_dict())
            new_b.state = transition(b.state, BatchState.PENDING)
            new_b.owner = ""
            new_b.lease_expires_at = ""
            new_b.updated_at = now_iso()
            snap.batches[i] = new_b
            reclaimed.append(new_b)
            changed = True
        if changed:
            try:
                self._save(snap)
            except Exception:
                return []
        return reclaimed

    def pending_count(self) -> int:
        return sum(1 for b in self._load().batches if b.state == BatchState.PENDING)

    def terminal_count(self) -> int:
        return sum(1 for b in self._load().batches if is_terminal(b.state))
