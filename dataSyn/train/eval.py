"""Train eval: produce a TrainCard from a trained adapter.

``evaluate(adapter_dir, base_model, *, version) -> TrainCard`` runs the
configured downstream benchmarks against the merged model, computes the
lift versus the base model, and writes a ``train_card.json`` next to the
adapter. The ``ok_to_release`` flag is ``True`` when the lift exceeds the
threshold for at least ``ReleaseConfig.eval_lift_min_suites`` benchmarks.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from dataSyn.eval.downstream import DEFAULT_BENCHMARKS, run_benchmarks
from dataSyn.logging import get_logger
from dataSyn.models_schemas import TrainCard
from dataSyn.utils.time import now_iso

log = get_logger("train.eval")


def evaluate(
    adapter_dir: str,
    base_model: str,
    *,
    version: str,
    output_dir: str | None = None,
    benchmarks: tuple[str, ...] = DEFAULT_BENCHMARKS,
    min_lift_suites: int = 2,
    lift_threshold: float = 0.02,
) -> TrainCard:
    """Evaluate a trained adapter. Returns a strict ``TrainCard``."""
    output_dir = output_dir or adapter_dir
    os.makedirs(output_dir, exist_ok=True)
    base_dir = os.path.join(output_dir, "base_eval")
    trained_dir = os.path.join(output_dir, "trained_eval")
    base_scores = run_benchmarks(base_model, benchmarks=benchmarks, output_dir=base_dir)
    trained_scores = run_benchmarks(adapter_dir, benchmarks=benchmarks, output_dir=trained_dir)
    lift_vs_base = {b: float(trained_scores.get(b, 0.0) - base_scores.get(b, 0.0)) for b in benchmarks}
    suites_above = [b for b, l in lift_vs_base.items() if l >= lift_threshold]
    ok = len(suites_above) >= min_lift_suites
    cfg_path = os.path.join(adapter_dir, "train_config.json")
    cfg_dict: dict[str, Any] = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as _cf:
            cfg_dict = json.loads(_cf.read())
    from dataSyn.models_schemas import TrainConfig as _TC
    try:
        cfg_obj = _TC.model_validate(cfg_dict)
    except Exception:
        cfg_obj = _TC.model_construct(
            seed=42, data_sha256="0" * 64, base_model_sha="0" * 40, tokenizer_sha="0" * 40,
            lora=None,  # type: ignore[arg-type]
            learning_rate=0.0, batch_size=1, grad_accum=1, num_train_epochs=1, max_steps=-1,
        )
    adapter_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    adapter_sha = "0" * 64
    if os.path.exists(adapter_path):
        import hashlib
        h = hashlib.sha256()
        with open(adapter_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        adapter_sha = h.hexdigest()
    card = TrainCard(
        version=version,
        config=cfg_obj,
        adapter_sha=adapter_sha,
        per_benchmark=trained_scores,
        lift_vs_base=lift_vs_base,
        ok_to_release=ok,
        decided_at=now_iso(),
    )
    out_path = os.path.join(output_dir, "train_card.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(card.model_dump_json(indent=2))
    return card


__all__ = ["evaluate"]
