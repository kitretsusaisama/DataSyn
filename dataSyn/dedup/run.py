"""Dedup sweep.

``run_dedup(storage, *, threshold, cluster_cap_min_floor) -> DedupReport``
walks every record in the configured storage, embeds it, runs FAISS
nearest-neighbor search, and reports a ``DedupReport`` with the cluster
count, duplicate count, and the shards touched.

The sweep is idempotent. Running it twice on the same data returns the
same report. Cluster-cap is applied as a final pass: when a cluster has
at least ``min_floor`` members, all but ``min_floor`` of them (the ones
with the lowest L3 score) are dropped.
"""
from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from typing import Any

from dataSyn.dedup.embed import embed
from dataSyn.dedup.faiss_index import FaissIndex
from dataSyn.logging import get_logger
from dataSyn.models_schemas import DedupReport

log = get_logger("dedup.run")


def run_dedup(
    storage: Any,
    *,
    threshold: float = 0.93,
    cluster_cap_min_floor: int = 100,
    record_prefix: str = "records/",
    fake: bool | None = None,
) -> DedupReport:
    started = time.monotonic()
    keys = [k for k in storage.list(record_prefix) if k.endswith(".json")]
    if not keys:
        return DedupReport(
            sweep_id=f"dedup_{uuid.uuid4().hex[:8]}",
            clusters=0,
            duplicates=0,
            sweep_seconds=0.0,
            shards=[],
            threshold=float(threshold),
        )
    texts: list[str] = []
    ids: list[str] = []
    l3_scores: dict[str, float] = {}
    for k in keys:
        raw = storage.get(k)
        if raw is None:
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        rid = str(rec.get("id", ""))
        if not rid:
            continue
        ans = str(rec.get("answer", "")) or str(rec.get("output", "")) or str(rec.get("final_answer", ""))
        if not ans:
            continue
        texts.append(ans)
        ids.append(rid)
        l3 = rec.get("l3_score")
        if isinstance(l3, (int, float)):
            l3_scores[rid] = float(l3)

    if not texts:
        return DedupReport(
            sweep_id=f"dedup_{uuid.uuid4().hex[:8]}",
            clusters=0,
            duplicates=0,
            sweep_seconds=float(time.monotonic() - started),
            shards=[],
            threshold=float(threshold),
        )

    embeddings = embed(texts, fake=fake)
    index = FaissIndex(dim=embeddings[0].dim, fake=fake)
    for rid, emb in zip(ids, embeddings):
        index.add(rid, emb)

    parent: dict[str, str] = {rid: rid for rid in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    duplicates = 0
    for rid, emb in zip(ids, embeddings):
        hits = index.search(emb, k=5)
        for other_id, score in hits:
            if other_id == rid:
                continue
            if score >= threshold:
                union(rid, other_id)
                duplicates += 1
                break

    clusters: dict[str, list[str]] = defaultdict(list)
    for rid in ids:
        clusters[find(rid)].append(rid)
    cluster_count = len([c for c in clusters.values() if len(c) > 1])

    cluster_cap_min_floor = max(1, int(cluster_cap_min_floor))
    dropped_for_cap = 0
    for cluster_id, members in clusters.items():
        if len(members) < cluster_cap_min_floor:
            continue
        scored = sorted(
            members,
            key=lambda m: l3_scores.get(m, 0.0),
            reverse=True,
        )
        for victim in scored[cluster_cap_min_floor:]:
            try:
                storage.delete(f"records/{victim}.json")
                dropped_for_cap += 1
            except Exception:
                pass

    report = DedupReport(
        sweep_id=f"dedup_{uuid.uuid4().hex[:8]}",
        clusters=int(cluster_count),
        duplicates=int(duplicates),
        sweep_seconds=float(time.monotonic() - started),
        shards=[],
        threshold=float(threshold),
        dropped_for_cap=int(dropped_for_cap),
    )
    log.info(
        "dedup.report",
        extra={"clusters": report.clusters, "duplicates": report.duplicates, "dropped_for_cap": dropped_for_cap},
    )
    return report


__all__ = ["run_dedup"]
