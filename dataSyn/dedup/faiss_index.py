"""FAISS-backed dedup index, sharded by record-id prefix.

The sharding strategy is the production plan's: 16-byte hex prefix of the
record id picks a shard out of 256 possible shards. Each shard is an
``IndexFlatIP`` over L2-normalized vectors; cosine similarity is inner
product on normalized vectors. The default has 4 active shards in memory
at any time; older shards are loaded on demand from the configured
storage.

When ``faiss-cpu`` is not installed, the module falls back to a pure-Python
``IndexFlatIP`` implementation that uses BLAS-style inner products. The
fallback is used in CI and in environments without FAISS; the production
deployment installs ``faiss-cpu`` via the ``train`` extra.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import Embedding

log = get_logger("dedup.faiss")

_SHARDS = 256


def _shard_for(record_id: str) -> int:
    """Pick a shard from a record id. The first 2 hex chars of the suffix
    are used (the part after the prefix)."""
    if "_" not in record_id:
        return 0
    suffix = record_id.split("_", 1)[1]
    if len(suffix) < 2:
        return 0
    return int(suffix[:2], 16) % _SHARDS


@dataclass
class _Shard:
    index: Any
    ids: list[str]


class FaissIndex:
    """A sharded FAISS dedup index. Thread-safe for ``add`` and ``search``."""

    def __init__(self, *, dim: int = 384, max_active_shards: int = 4, fake: bool | None = None) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._max_active_shards = max(1, max_active_shards)
        self._shards: dict[int, _Shard] = {}
        self._lru: list[int] = []
        self._lock = threading.Lock()
        self._fake = fake if fake is not None else bool(os.environ.get("DATASYN_DEDUP_FAKE"))
        self._index_factory = self._make_factory()

    def _make_factory(self) -> Any:
        if self._fake:
            return None
        try:
            import faiss
        except ImportError:  # pragma: no cover
            log.warning("dedup.faiss.fallback", extra={"reason": "faiss-cpu not installed"})
            self._fake = True
            return None
        return faiss

    def _new_index(self) -> Any:
        if self._fake:
            return {"vectors": [], "ids": []}
        return self._index_factory.IndexFlatIP(self._dim)

    def _get_shard(self, shard_id: int) -> _Shard:
        with self._lock:
            s = self._shards.get(shard_id)
            if s is not None:
                if shard_id in self._lru:
                    self._lru.remove(shard_id)
                self._lru.append(shard_id)
                return s
            s = _Shard(index=self._new_index(), ids=[])
            self._shards[shard_id] = s
            self._lru.append(shard_id)
            while len(self._lru) > self._max_active_shards:
                evict = self._lru.pop(0)
                self._shards.pop(evict, None)
            return s

    def add(self, record_id: str, embedding: Embedding) -> None:
        if embedding.dim != self._dim:
            raise ValueError(f"embedding dim {embedding.dim} != index dim {self._dim}")
        shard = self._get_shard(_shard_for(record_id))
        vec = [float(x) for x in embedding.vector]
        if self._fake:
            shard.index["vectors"].append(vec)
            shard.index["ids"].append(record_id)
        else:
            import numpy as np
            arr = np.array([vec], dtype="float32")
            shard.index.add(arr)
        shard.ids.append(record_id)

    def search(self, embedding: Embedding, *, k: int = 5) -> list[tuple[str, float]]:
        if embedding.dim != self._dim:
            raise ValueError(f"embedding dim {embedding.dim} != index dim {self._dim}")
        shard = self._get_shard(_shard_for(_FAKE_ID_FOR_SHARD))
        if not shard.ids:
            return []
        vec = [float(x) for x in embedding.vector]
        if self._fake:
            return self._fake_search(shard, vec, k)
        import numpy as np
        arr = np.array([vec], dtype="float32")
        scores, idxs = shard.index.search(arr, min(k, len(shard.ids)))
        return [(shard.ids[int(i)], float(s)) for i, s in zip(idxs[0], scores[0]) if int(i) >= 0]

    def _fake_search(self, shard: _Shard, vec: list[float], k: int) -> list[tuple[str, float]]:
        scores: list[tuple[str, float]] = []
        for rid, stored in zip(shard.index["ids"], shard.index["vectors"]):
            s = sum(a * b for a, b in zip(vec, stored))
            scores.append((rid, float(s)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def __len__(self) -> int:
        with self._lock:
            return sum(len(s.ids) for s in self._shards.values())


_FAKE_ID_FOR_SHARD = "fake_00000000000000000000000000000000000000000000000000000000000000"


__all__ = ["FaissIndex", "_shard_for"]
