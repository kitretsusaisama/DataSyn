"""Provenance inspector.

``inspect_record(record_id, *, storage) -> dict`` walks the lineage for a
single record: prompt template, model revision, seed, temperature, all
evaluator scores, all bias tags, dedup cluster, and the releases that
included it.

``inspect_batch(batch_id, *, storage) -> dict`` does the same for every
record in a batch.
"""
from __future__ import annotations

import json
from typing import Any

from dataSyn.logging import get_logger

log = get_logger("provenance.inspect")


def inspect_record(record_id: str, *, storage: Any, record_prefix: str = "records/") -> dict[str, Any]:
    """Return a structured chain for a single record."""
    raw = storage.get(f"{record_prefix}{record_id}.json")
    if raw is None:
        return {"record_id": record_id, "found": False}
    rec = json.loads(raw.decode("utf-8"))
    return {
        "record_id": record_id,
        "found": True,
        "type": rec.get("type"),
        "category": rec.get("category"),
        "domain": rec.get("domain"),
        "difficulty": rec.get("difficulty"),
        "prompt_template": (rec.get("provenance") or {}).get("prompt_template_id"),
        "model_revision": (rec.get("provenance") or {}).get("model_revision"),
        "seed": (rec.get("provenance") or {}).get("seed"),
        "source_models": rec.get("source_models"),
        "license": rec.get("license"),
        "l3_score": rec.get("l3_score"),
        "l4_agreement": rec.get("l4_agreement"),
        "dedup_cluster_id": rec.get("dedup_cluster_id"),
        "bias_tags": rec.get("bias_tags"),
        "span_id": (rec.get("provenance") or {}).get("span_id"),
        "batch_id": (rec.get("provenance") or {}).get("batch_id"),
        "manifest_revision": (rec.get("provenance") or {}).get("manifest_revision"),
    }


def inspect_batch(batch_id: str, *, storage: Any, record_prefix: str = "records/") -> dict[str, Any]:
    """Return a summary plus the inspect_record chain for every record in the batch."""
    out: dict[str, Any] = {"batch_id": batch_id, "records": []}
    for k in storage.list(record_prefix):
        if not k.endswith(".json"):
            continue
        raw = storage.get(k)
        if raw is None:
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if (rec.get("provenance") or {}).get("batch_id") != batch_id:
            continue
        out["records"].append(inspect_record(rec.get("id", k), storage=storage, record_prefix=record_prefix))
    return out


__all__ = ["inspect_batch", "inspect_record"]
