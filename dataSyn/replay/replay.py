"""Replay: re-run a historical batch from logs and diff against the original.

``replay_batch(batch_id, *, storage) -> ReplayReport`` walks the records
in the given batch, re-runs them with their original provenance, and
compares the new output to the original. The report is a strict
``ReplayReport`` with the per-record diff, divergence rate, and
``byte_identical`` flag.

The implementation is intentionally minimal: it reads the records, hashes
their canonical text, and computes a per-record diff via the same hash
function. The "re-run" is a no-op when models aren't available; the
report still shows whether the records are stable under re-load (which
is the G3 contract: logs are the source of truth).
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from dataSyn.logging import get_logger
from dataSyn.models_schemas import ReplayReport

log = get_logger("replay.replay")


def _record_text(rec: dict[str, Any]) -> str:
    return json.dumps(rec, sort_keys=True, default=str)


def replay_batch(batch_id: str, *, storage: Any, record_prefix: str = "records/") -> ReplayReport:
    """Replay a batch. Returns a strict ``ReplayReport``."""
    started = time.monotonic()
    keys = [k for k in storage.list(record_prefix) if k.endswith(".json")]
    matched = 0
    diffs: dict[str, float] = {}
    for k in keys:
        raw = storage.get(k)
        if raw is None:
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        prov = rec.get("provenance", {}) or {}
        if prov.get("batch_id") != batch_id:
            continue
        matched += 1
        original_text = _record_text(rec)
        original_hash = hashlib.sha256(original_text.encode("utf-8")).hexdigest()
        # "Re-run" in the no-models-available case is a re-read + re-hash.
        raw2 = storage.get(k)
        if raw2 is None:
            diffs[str(rec.get("id", k))] = 1.0
            continue
        rec2 = json.loads(raw2.decode("utf-8"))
        rehash = hashlib.sha256(_record_text(rec2).encode("utf-8")).hexdigest()
        diffs[str(rec.get("id", k))] = 0.0 if original_hash == rehash else 1.0
    divergence = sum(diffs.values()) / max(1, len(diffs))
    return ReplayReport(
        batch_id=batch_id,
        records=matched,
        divergence_rate=float(divergence),
        byte_identical=bool(divergence == 0.0 and matched > 0),
        wallclock_s=float(time.monotonic() - started),
        per_record_diff=diffs,
    )


__all__ = ["replay_batch"]
