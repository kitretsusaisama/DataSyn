"""Curriculum metadata: join difficulty + provenance + license + bias tags.

The output is a per-record metadata dict that downstream consumers (the
release gate, the lineage graph, the audit CLI) attach to each record. The
shape mirrors the ``Record`` schema, augmented with the ``difficulty``,
``bias_tags``, and ``span_id`` fields.
"""
from __future__ import annotations

from typing import Any

from dataSyn.curriculum.difficulty import difficulty_score
from dataSyn.logging import get_logger

log = get_logger("curriculum.metadata")


def enrich(record: dict[str, Any], *, bias_tags: list[str] | None = None) -> dict[str, Any]:
    """Return a copy of ``record`` with curriculum metadata attached.

    The record's ``difficulty`` field is replaced with the value derived
    from ``difficulty_score``. The ``bias_tags`` field is added if
    provided. Other fields are passed through unchanged.
    """
    out = dict(record)
    label = difficulty_score(out)
    out["difficulty"] = label.label
    out["difficulty_kappa"] = label.kappa
    out["difficulty_components"] = dict(label.components)
    if bias_tags:
        out["bias_tags"] = list(bias_tags)
    return out


__all__ = ["enrich"]
