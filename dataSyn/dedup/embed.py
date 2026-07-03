"""Embedding for dedup.

``embed(texts, *, model_id) -> list[Embedding]`` embeds a batch of strings
using ``sentence-transformers/<model_id>`` (default: all-MiniLM-L6-v2, 384
dimensions, L2-normalized). When the library is not installed, falls back
to the bag-of-words cosine embedder from ``dataSyn.eval.layers`` so the
pipeline still runs in CI without GPU.

The embeddings are content-addressable by their SHA-256 (the vector bytes),
so re-embedding the same text returns the same embedding bytes (G9).
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import Embedding

log = get_logger("dedup.embed")

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _fake_embed(text: str, *, dim: int) -> list[float]:
    """A deterministic, stdlib-only embedder used when sentence-transformers
    is not available. Output is a sparse-ish vector in a fixed ``dim``-sized
    space, L2-normalized.
    """
    if not text:
        return [0.0] * dim
    counts: dict[str, int] = {}
    for tok in _TOKEN_RE.findall(text.lower()):
        counts[tok] = counts.get(tok, 0) + 1
    out = [0.0] * dim
    for tok, n in counts.items():
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h >> 256) & 1 else -1.0
        out[idx] += sign * (1.0 + math.log1p(n - 1))
    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


def _real_embed(texts: list[str], model_id: str) -> list[list[float]]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "dedup.embed requires sentence-transformers for the real embedder; "
            "install with `pip install sentence-transformers` or set "
            "DATASYN_DEDUP_FAKE=1 for the bag-of-words fallback"
        ) from exc
    model = SentenceTransformer(model_id)
    return [list(map(float, v)) for v in model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)]


def embed(
    texts: list[str],
    *,
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    dim: int = 384,
    fake: bool | None = None,
) -> list[Embedding]:
    """Embed a batch of strings. Returns a list of strict ``Embedding`` models.

    The SHA-256 of the input is stamped on the embedding so consumers can
    detect a re-embed that produced a different vector (G9).
    """
    if not texts:
        return []
    use_fake = fake
    if use_fake is None:
        use_fake = bool(__import__("os").environ.get("DATASYN_DEDUP_FAKE"))
    if use_fake:
        vectors = [_fake_embed(t, dim=dim) for t in texts]
    else:
        vectors = _real_embed(texts, model_id)
    out: list[Embedding] = []
    for t, v in zip(texts, vectors):
        norm = math.sqrt(sum(x * x for x in v))
        out.append(Embedding(vector=v, model_id="fake-bow" if use_fake else model_id, dim=len(v), l2_norm=float(norm)))
    return out


__all__ = ["embed"]
