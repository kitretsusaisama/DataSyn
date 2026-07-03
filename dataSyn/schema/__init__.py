"""Pydantic-based strict schema core.

Every storage-bound, transport-bound, and I/O-bound object in dataSyn is a
`StrictModel` subclass. See `dataSyn.schema.base` for the base class and
`dataSyn.schema.registry` for the central schema registry.

The contract is enforced:

- `extra='forbid'`            Unknown fields are a hard error.
- `frozen=True`               Mutation is a hard error (use ``model_copy(update=...)``).
- `str_strip_whitespace=True` Inputs are normalized.
- `populate_by_name=True`     Aliases and field names both work.
- `ser_json_bytes='base64'`   ``bytes`` round-trip through JSON safely.
"""
from __future__ import annotations

from dataSyn.schema.base import (
    BaseModel,            # re-export so callers can ``isinstance(x, BaseModel)``
    Field,
    JsonValue,
    SchemaError,
    StrictModel,
    field_validator,
    model_validator,
    validate_io,
)
from dataSyn.schema.registry import (
    dump_schemas,
    get_schema,
    iter_schemas,
    load_schema,
    register_schema,
    registered_models,
)

__all__ = [
    "BaseModel",
    "Field",
    "JsonValue",
    "SchemaError",
    "StrictModel",
    "dump_schemas",
    "field_validator",
    "get_schema",
    "iter_schemas",
    "load_schema",
    "model_validator",
    "register_schema",
    "registered_models",
    "validate_io",
]
