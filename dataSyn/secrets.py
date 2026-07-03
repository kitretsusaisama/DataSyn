"""Secrets: env-first, yaml-fallback, never logged.

The shape of every secret slot is declared statically in ``SECRET_SLOTS``
so the ``dataSyn secrets doctor`` CLI can report presence/absence + a
SHA-256 prefix of each present value *without ever printing the value*.

Sources, in order of precedence:

1. Environment variable (e.g. ``DATASYN_R2_ACCESS_KEY_ID``).
2. ``configs/secrets.yaml`` if present and the slot is declared there.
3. Missing.

The doctor CLI never prints a value, even when the source is YAML. The
SHA-256 prefix is the first 16 hex characters of ``sha256(value)``; it is
enough to distinguish two distinct values but not enough to brute-force the
value.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from dataSyn.models_schemas import SecretsReport, SecretPresence
from dataSyn.logging import get_logger

log = get_logger("secrets")

# Static catalog of every secret slot the package knows about. The order is
# the order ``secrets doctor`` reports them.
SECRET_SLOTS: list[dict[str, Any]] = [
    {"name": "huggingface.token", "env": "HUGGINGFACE_TOKEN", "yaml_key": "huggingface.token", "required": False},
    {"name": "r2.account_id", "env": "R2_ACCOUNT_ID", "yaml_key": "r2.account_id", "required": False},
    {"name": "r2.access_key_id", "env": "R2_ACCESS_KEY_ID", "yaml_key": "r2.access_key_id", "required": False},
    {"name": "r2.secret_access_key", "env": "R2_SECRET_ACCESS_KEY", "yaml_key": "r2.secret_access_key", "required": False},
    {"name": "r2.bucket", "env": "R2_BUCKET", "yaml_key": "r2.bucket", "required": False},
    {"name": "drive.service_account_json", "env": "DRIVE_SERVICE_ACCOUNT_JSON", "yaml_key": "drive.service_account_json", "required": False},
    {"name": "api.bearer_token", "env": "DATASYN_API_BEARER_TOKEN", "yaml_key": "api.bearer_token", "required": False},
    {"name": "judge.api_key", "env": "JUDGE_API_KEY", "yaml_key": "judge.api_key", "required": False},
    {"name": "github.token", "env": "GITHUB_TOKEN", "yaml_key": "github.token", "required": False},
    {"name": "search.api_key", "env": "SEARCH_API_KEY", "yaml_key": "search.api_key", "required": False},
]


@dataclass(frozen=True)
class SecretSlot:
    name: str
    env: str | None
    yaml_key: str | None
    required: bool


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (yaml.YAMLError, OSError) as exc:
        log.warning("secrets.yaml unreadable", extra={"err": str(exc)})
        return {}
    return data if isinstance(data, dict) else {}


def _dotted_get(d: dict[str, Any], dotted: str) -> Any:
    cursor: Any = d
    for part in dotted.split("."):
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(part)
    return cursor


def _sha256_prefix(value: str, *, length: int = 16) -> str:
    h = hashlib.sha256()
    h.update(value.encode("utf-8"))
    return h.hexdigest()[:length]


def load_secret_value(slot: SecretSlot, *, yaml_path: Path | None = None) -> str | None:
    """Return the secret value for a slot, or None.

    Order: env var first, then ``configs/secrets.yaml`` dotted key. Never logs
    the value. Callers that need the value should cache it and pass it
    through to the consumer (e.g. an S3 client). The doctor CLI never calls
    this.
    """
    if slot.env and slot.env in os.environ:
        v = os.environ[slot.env]
        if v:
            return v
    if yaml_path is not None:
        yaml_path = Path(yaml_path)
    if slot.yaml_key and yaml_path is not None:
        data = _load_yaml(yaml_path)
    else:
        data = {}
        v = _dotted_get(data, slot.yaml_key)
        if isinstance(v, str) and v:
            return v
    return None


def report(*, yaml_path: Path | None = None) -> SecretsReport:
    """Build a strict ``SecretsReport`` for the CLI to print.

    Never includes a value; only the SHA-256 prefix is included. The
    structured report is the only public shape so consumers can rely on
    ``extra='forbid'`` enforcement.
    """
    if yaml_path is not None:
        yaml_path = Path(yaml_path)
    presences: list[SecretPresence] = []
    missing: list[str] = []
    for slot_dict in SECRET_SLOTS:
        slot = SecretSlot(**slot_dict)
        value = load_secret_value(slot, yaml_path=yaml_path)
        if value is None:
            presences.append(SecretPresence(name=slot.name, present=False, source="missing", required=slot.required))
            if slot.required:
                missing.append(slot.name)
            continue
        if slot.env and os.environ.get(slot.env) == value:
            source: Any = "env"
        else:
            source = "yaml"
        presences.append(
            SecretPresence(
                name=slot.name,
                present=True,
                source=source,
                sha256_prefix=_sha256_prefix(value),
                required=slot.required,
            )
        )
    return SecretsReport(secrets=presences, ok=not missing, missing_required=missing)


__all__ = [
    "SECRET_SLOTS",
    "SecretSlot",
    "SecretsReport",
    "load_secret_value",
    "report",
]
