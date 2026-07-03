"""Lineage graph: write a Parquet file with one row per record.

The graph connects records to batches, batches to manifests, and
manifests to releases. The columns match the production plan:

- record_id, batch_id, manifest_revision
- model_revision, prompt_template_sha, seed
- source_datasets, license, difficulty
- l3_score, l4_agreement, dedup_cluster_id, cost_usd
- span_id

When pyarrow is not installed, the function falls back to writing
``lineage.jsonl`` with the same columns. The lineage is queryable via
DuckDB in production.
"""
from __future__ import annotations

import json
import os
from typing import Any

from dataSyn.logging import get_logger

log = get_logger("release.lineage")


def build_lineage(
    storage: Any,
    *,
    output_dir: str,
    record_prefix: str = "records/",
) -> str:
    """Walk every record in ``storage`` and write the lineage file.

    Returns the path to the written file (``lineage.parquet`` or
    ``lineage.jsonl`` when pyarrow is unavailable).
    """
    os.makedirs(output_dir, exist_ok=True)
    keys = [k for k in storage.list(record_prefix) if k.endswith(".json")]
    rows: list[dict[str, Any]] = []
    for k in keys:
        raw = storage.get(k)
        if raw is None:
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        prov = rec.get("provenance", {}) or {}
        rows.append({
            "record_id": rec.get("id", ""),
            "batch_id": prov.get("batch_id", ""),
            "manifest_revision": prov.get("manifest_revision", 0),
            "model_revision": prov.get("model_revision", ""),
            "prompt_template_sha": prov.get("prompt_template_sha", ""),
            "seed": prov.get("seed", 0),
            "source_datasets": rec.get("source_datasets", []),
            "license": rec.get("license", {}),
            "difficulty": rec.get("difficulty", "medium"),
            "l3_score": rec.get("l3_score", 0.0),
            "l4_agreement": rec.get("l4_agreement", 0.0),
            "dedup_cluster_id": rec.get("dedup_cluster_id", ""),
            "cost_usd": rec.get("cost_usd", 0.0),
            "span_id": prov.get("span_id", ""),
        })

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        table = pa.Table.from_pylist(rows)
        path = os.path.join(output_dir, "lineage.parquet")
        pq.write_table(table, path)
    except ImportError:
        path = os.path.join(output_dir, "lineage.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
    log.info("release.lineage.written", extra={"path": path, "rows": len(rows)})
    return path


__all__ = ["build_lineage"]
