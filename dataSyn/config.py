"""Configuration loading with env-var override."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _coerce(s: str) -> Any:
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null" or s == "":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge: lists/scalars replace, dicts merge."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _apply_env_overrides(cfg: dict[str, Any], prefix: str = "DATASYN__") -> dict[str, Any]:
    """Apply env-var overrides like DATASYN__PIPELINE__TEMPERATURE=0.9."""
    result = dict(cfg)
    plen = len(prefix)
    for env_key, env_value in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        path = env_key[plen:].lower().split("__")
        cursor: Any = result
        for key in path[:-1]:
            if not isinstance(cursor, dict):
                cursor = {}
            cursor = cursor.setdefault(key, {})
        cursor[path[-1]] = _coerce(env_value)
    return result


def load_config(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load a YAML config, apply env overrides, then explicit overrides."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    cfg = _apply_env_overrides(raw)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def merge_configs(*paths: str | Path) -> dict[str, Any]:
    """Load and merge multiple configs in order (later overrides earlier)."""
    merged: dict[str, Any] = {}
    for path in paths:
        merged = _deep_merge(merged, load_config(path))
    return merged
