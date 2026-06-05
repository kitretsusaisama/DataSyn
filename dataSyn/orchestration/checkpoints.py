"""Per-worker checkpoint. Idempotent resume."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dataSyn.utils.time import now_iso


@dataclass
class Checkpoint:
    worker_id: str
    current_batch: str = ""
    within_batch_index: int = 0
    records_done_total: int = 0
    last_updated: str = field(default_factory=now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Checkpoint:
        return cls(
            worker_id=str(d["worker_id"]),
            current_batch=str(d.get("current_batch", "")),
            within_batch_index=int(d.get("within_batch_index", 0)),
            records_done_total=int(d.get("records_done_total", 0)),
            last_updated=str(d.get("last_updated", now_iso())),
        )


class LocalCheckpoint:
    """Per-worker checkpoint persisted locally. Resumable on restart."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.touch()

    @property
    def path(self) -> Path:
        return self._path

    def load(self, worker_id: str) -> Checkpoint:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return Checkpoint(worker_id=worker_id)
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return Checkpoint(worker_id=worker_id)
        if data.get("worker_id") != worker_id:
            return Checkpoint(worker_id=worker_id)
        return Checkpoint.from_dict(data)

    def save(self, ckpt: Checkpoint) -> None:
        ckpt.last_updated = now_iso()
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(ckpt.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path)

    def clear(self) -> None:
        if self._path.exists():
            self._path.unlink()
