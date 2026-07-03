"""Configuration loading with env-var override + strict typed view.

The legacy dict-returning ``load_config`` is preserved so existing call sites
keep working. New code should call ``load_config_typed`` which validates the
loaded YAML against the ``AppConfig2`` strict model. Validation runs through
``dataSyn.schema`` so unknown fields, missing required fields, and type
mismatches all raise ``SchemaError`` with a structured diff.

The strict view is the single source of truth for downstream code; the dict
view is preserved for backward compatibility and for code paths that need
to introspect arbitrary keys.

The legacy YAML groups (``pipeline.debate``, ``dedup.cluster_cap``,
``orchestration.journal``, ``audit.cadence``, ``audit.thresholds``,
``release.thresholds``) are flattened into the strict model by
``_legacy_yaml_to_strict``. This adapter is the single place where the YAML
shape and the strict shape meet.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from dataSyn.config_models import AppConfig2
from dataSyn.schema.base import SchemaError, StrictModel, validate_io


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
    """Load a YAML config, apply env overrides, then explicit overrides.

    Returns a plain dict. Use ``load_config_typed`` for a strict-validated
    ``AppConfig2`` view.
    """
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


def _legacy_yaml_to_strict(cfg: dict[str, Any]) -> dict[str, Any]:
    """Flatten the legacy YAML groups into the strict model shape.

    The strict model is the single source of truth for downstream code; this
    adapter is the only place that knows about the legacy YAML shape.
    """
    out = dict(cfg)

    pipeline = out.get("pipeline")
    if isinstance(pipeline, dict):
        if "debate" in pipeline and isinstance(pipeline["debate"], dict):
            debate = pipeline.pop("debate")
            pipeline["debate_enabled"] = bool(debate.get("enabled", False))
            pipeline["debate_max_rounds"] = int(debate.get("max_rounds", 2))

    dedup = out.get("dedup")
    if isinstance(dedup, dict):
        if "cluster_cap" in dedup and isinstance(dedup["cluster_cap"], dict):
            cap = dedup.pop("cluster_cap")
            dedup["cluster_cap_enabled"] = bool(cap.get("enabled", True))
            dedup["cluster_cap_min_floor"] = int(cap.get("min_floor", 100))

    orch = out.get("orchestration")
    if isinstance(orch, dict):
        if "journal" in orch and isinstance(orch["journal"], dict):
            j = orch.pop("journal")
            orch["journal_local_path"] = str(j.get("local_path", ".dataSyn/journal.jsonl"))
            orch["journal_remote_prefix"] = str(j.get("remote_prefix", "journals"))

    audit = out.get("audit")
    if isinstance(audit, dict):
        if "cadence" in audit and isinstance(audit["cadence"], dict):
            cad = audit.pop("cadence")
            audit["cadence_bias"] = str(cad.get("bias", "weekly"))
            audit["cadence_drift"] = str(cad.get("drift", "nightly"))
            audit["cadence_license"] = str(cad.get("license", "on_release"))
        if "thresholds" in audit and isinstance(audit["thresholds"], dict):
            thr = audit.pop("thresholds")
            audit["coverage_cvm_max"] = float(thr.get("coverage_cvm_max", 0.30))
            audit["model_entropy_min"] = float(thr.get("model_entropy_min", 0.8))
            audit["refusal_rate_max"] = float(thr.get("refusal_rate_max", 0.02))
            audit["difficulty_kappa_min"] = float(thr.get("difficulty_kappa_min", 0.4))

    release = out.get("release")
    if isinstance(release, dict):
        if "thresholds" in release and isinstance(release["thresholds"], dict):
            thr = release.pop("thresholds")
            release["validator_pass_rate"] = float(thr.get("validator_pass_rate", 0.95))
            release["dup_rate"] = float(thr.get("dup_rate", 0.05))
            release["judge_p50_quality"] = float(thr.get("judge_p50_quality", 4.0))
            release["eval_lift_min_suites"] = int(thr.get("eval_lift_min_suites", 2))
            release["coverage_cvm_max"] = float(thr.get("coverage_cvm_max", 0.30))
            release["refusal_rate_max"] = float(thr.get("refusal_rate_max", 0.02))
        if "license_allowlist" in release:
            release["license_allowlist"] = list(release["license_allowlist"])
        if "denied_license_flags" in release:
            release["denied_license_flags"] = list(release["denied_license_flags"])


    logging = out.get("logging")
    if isinstance(logging, dict) and "json" in logging:
        logging["json_output"] = bool(logging.pop("json"))

    return out


@validate_io()
def load_config_typed(
    path: str | Path, overrides: dict[str, Any] | None = None
) -> AppConfig2:
    """Load + validate a config. Returns a strict ``AppConfig2`` instance.

    Unknown keys in any section raise ``SchemaError`` with the offending
    field path. Existing tests that read the dict can call ``load_config``
    instead; new code should prefer this entry point.
    """
    cfg = load_config(path, overrides=overrides)
    cfg = _legacy_yaml_to_strict(cfg)
    try:
        return AppConfig2.model_validate(cfg)
    except Exception as exc:
        from pydantic import ValidationError
        if isinstance(exc, ValidationError):
            raise SchemaError.from_validation(exc, model="AppConfig2") from exc
        raise


def default_config() -> AppConfig2:
    """Return the default ``AppConfig2`` (all defaults)."""
    return AppConfig2()


def merge_configs(*paths: str | Path) -> dict[str, Any]:
    """Load and merge multiple configs in order (later overrides earlier)."""
    merged: dict[str, Any] = {}
    for path in paths:
        merged = _deep_merge(merged, load_config(path))
    return merged


__all__ = [
    "AppConfig2",
    "SchemaError",
    "StrictModel",
    "default_config",
    "load_config",
    "load_config_typed",
    "merge_configs",
    "validate_io",
]
