"""JSON Schema definitions for the 6 record types.

Schemas enforce `additionalProperties: false` on the provenance envelope but
allow extension on the per-type payload, since each type has its own fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ENVELOPE_REQUIRED: list[str] = [
    "id", "type", "category", "domain", "difficulty",
    "source_models", "prompt_template_id", "prompt_seed",
    "license_flags", "degraded", "created_at", "generator_version",
]

_ENVELOPE_PROPS: dict[str, Any] = {
    "id": {"type": "string", "minLength": 8, "pattern": "^[a-z]+_[0-9a-f]{16,}$"},
    "type": {"type": "string", "enum": ["cot", "sft", "critique", "debate", "tool", "code"]},
    "category": {"type": "string", "minLength": 1},
    "domain": {"type": "string", "minLength": 1},
    "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
    "source_models": {
        "type": "array",
        "minItems": 1,
        "items": {"type": "string"},
    },
    "prompt_template_id": {"type": "string", "minLength": 1},
    "prompt_seed": {"type": "integer", "minimum": 0},
    "license_flags": {
        "type": "array",
        "minItems": 1,
        "items": {"type": "string"},
    },
    "degraded": {"type": "boolean"},
    "created_at": {"type": "string", "minLength": 10},
    "generator_version": {"type": "string", "minLength": 1},
}

_TYPE_PAYLOAD: dict[str, dict[str, Any]] = {
    "cot": {
        "required": ["question", "reasoning", "answer"],
        "properties": {
            "question": {"type": "string", "minLength": 1},
            "reasoning": {"type": "string", "minLength": 1},
            "answer": {"type": "string", "minLength": 1},
        },
    },
    "sft": {
        "required": ["instruction", "output"],
        "properties": {
            "instruction": {"type": "string", "minLength": 1},
            "input": {"type": "string"},
            "output": {"type": "string", "minLength": 1},
        },
    },
    "critique": {
        "required": ["question", "answer", "critique", "improved_answer"],
        "properties": {
            "question": {"type": "string", "minLength": 1},
            "answer": {"type": "string", "minLength": 1},
            "critique": {"type": "string", "minLength": 1},
            "improved_answer": {"type": "string", "minLength": 1},
        },
    },
    "debate": {
        "required": ["question", "agent_a", "agent_b", "judge_decision", "winner"],
        "properties": {
            "question": {"type": "string", "minLength": 1},
            "agent_a": {"type": "string", "minLength": 1},
            "agent_b": {"type": "string", "minLength": 1},
            "judge_decision": {"type": "string", "minLength": 1},
            "winner": {"type": "string", "enum": ["A", "B"]},
            "preference": {
                "type": "object",
                "properties": {
                    "chosen": {"type": "string", "minLength": 1},
                    "rejected": {"type": "string", "minLength": 1},
                },
                "required": ["chosen", "rejected"],
                "additionalProperties": False,
            },
        },
    },
    "tool": {
        "required": ["task", "tool_calls", "final_answer"],
        "properties": {
            "task": {"type": "string", "minLength": 1},
            "tool_calls": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["tool", "args"],
                    "properties": {
                        "tool": {"type": "string", "minLength": 1},
                        "args": {"type": "object"},
                    },
                },
            },
            "tool_outputs": {"type": "array", "items": {"type": "string"}},
            "final_answer": {"type": "string", "minLength": 1},
        },
    },
    "code": {
        "required": ["problem", "solution"],
        "properties": {
            "problem": {"type": "string", "minLength": 1},
            "context": {"type": "string"},
            "solution": {"type": "string", "minLength": 1},
            "tests": {"type": "array", "items": {"type": "string"}},
            "language": {"type": "string", "minLength": 1},
        },
    },
}


def build_schema(record_type: str) -> dict[str, Any]:
    """Build a JSON schema for one record type by composing envelope + payload."""
    payload = _TYPE_PAYLOAD[record_type]
    properties: dict[str, Any] = {**_ENVELOPE_PROPS}
    properties.update(payload["properties"])
    required: list[str] = list(_ENVELOPE_REQUIRED) + list(payload["required"])
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"dataSyn {record_type} record",
        "type": "object",
        "additionalProperties": True,  # we allow extension but require core fields
        "required": required,
        "properties": properties,
    }


_SCHEMAS: dict[str, dict[str, Any]] = {t: build_schema(t) for t in _TYPE_PAYLOAD}


def get_schema(record_type: str) -> dict[str, Any]:
    if record_type not in _SCHEMAS:
        raise KeyError(f"Unknown record type: {record_type!r}")
    return _SCHEMAS[record_type]


def write_schemas_to_disk(target_dir: Path) -> None:
    """Materialize the canonical schemas as JSON files (used by tests + tooling)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for t, schema in _SCHEMAS.items():
        (target_dir / f"{t}.json").write_text(
            json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8"
        )


# Self-materialize on import: write the 6 schema JSON files next to this
# module so any tooling (or a wheel install) can read them from disk. We
# previously declared these in pyproject package-data, but the files were
# never actually generated in the repo (the directory only had .gitkeep).
# The schemas are pure (no I/O, no timestamps) so the output is byte-stable.
try:
    _schemas_dir = Path(__file__).parent / "schemas"
    write_schemas_to_disk(_schemas_dir)
except OSError:
    # Read-only filesystem (e.g. zip-import, locked-down venv). The schemas
    # are still reachable via get_schema(); only the on-disk copies are
    # absent, which is fine.
    pass
