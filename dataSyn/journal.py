"""Write-ahead journal. Local + remote. Idempotent replay on startup (G2)."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from dataSyn.ids import payload_hash
from dataSyn.utils.time import now_iso


@dataclass
class JournalEntry:
    ts: str
    record_id: str
    batch_id: str
    attempt: int
    payload_hash: str
    status: str  # "pending" | "written" | "failed"
    error: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> JournalEntry:
        d = json.loads(s)
        return cls(**d)


def make_entry(
    *,
    record_id: str,
    batch_id: str,
    payload: bytes | str,
    attempt: int = 1,
) -> JournalEntry:
    return JournalEntry(
        ts=now_iso(),
        record_id=record_id,
        batch_id=batch_id,
        attempt=attempt,
        payload_hash=payload_hash(payload),
        status="pending",
    )


class LocalJournal:
    """Append-only JSONL journal on local filesystem with fsync."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self._path.exists():
            self._path.touch()

    @property
    def path(self) -> Path:
        return self._path

    def append(self, entry: JournalEntry) -> None:
        with self._lock, self._path.open("a", encoding="utf-8") as f:
            f.write(entry.to_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def iter_all(self) -> Iterable[JournalEntry]:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield JournalEntry.from_json(line)

    def pending(self) -> list[JournalEntry]:
        return [e for e in self.iter_all() if e.status == "pending"]

    def mark_written(self, record_id_value: str) -> bool:
        """Mark all entries with this record_id as 'written'. Returns True if changed."""
        with self._lock:
            entries = list(self.iter_all())
            changed = False
            for e in entries:
                if e.record_id == record_id_value and e.status != "written":
                    e.status = "written"
                    changed = True
            if changed:
                self._atomic_write(entries)
            return changed

    def mark_failed(self, record_id_value: str, error: str) -> bool:
        with self._lock:
            entries = list(self.iter_all())
            changed = False
            for e in entries:
                if e.record_id == record_id_value and e.status != "failed":
                    e.status = "failed"
                    e.error = error
                    changed = True
            if changed:
                self._atomic_write(entries)
            return changed

    def compact(self) -> int:
        """Drop pending entries that have a matching 'written' later. Returns count removed."""
        with self._lock:
            entries = list(self.iter_all())
            written = {e.record_id for e in entries if e.status == "written"}
            kept = [
                e for e in entries
                if not (e.status == "pending" and e.record_id in written)
            ]
            removed = len(entries) - len(kept)
            if removed > 0:
                self._atomic_write(kept)
            return removed

    def replay(self) -> list[JournalEntry]:
        """Return all entries, oldest first. Used for idempotent recovery."""
        return list(self.iter_all())

    def _atomic_write(self, entries: list[JournalEntry]) -> None:
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(e.to_json() + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._path)
