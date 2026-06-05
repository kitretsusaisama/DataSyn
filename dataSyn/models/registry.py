"""Model registry: maps short id -> HF repo + revision + license."""

from __future__ import annotations

from typing import Any

REGISTRY: dict[str, dict[str, Any]] = {
    "qwen2.5-3b-instruct": {
        "hf_repo": "Qwen/Qwen2.5-3B-Instruct",
        "license": "apache-2.0",
        "role": ["answer", "judge"],
        "vram_gb": 8,
    },
    "phi-3.5-mini-instruct": {
        "hf_repo": "microsoft/Phi-3.5-mini-instruct",
        "license": "mit",
        "role": ["answer", "critic"],
        "vram_gb": 4,
    },
    "gemma-2-2b-it": {
        "hf_repo": "google/gemma-2-2b-it",
        "license": "gemma-tou",
        "role": ["answer", "critic"],
        "vram_gb": 6,
    },
}


def lookup(short_id: str) -> dict[str, Any]:
    if short_id not in REGISTRY:
        raise KeyError(f"Unknown model: {short_id!r}")
    return dict(REGISTRY[short_id])
