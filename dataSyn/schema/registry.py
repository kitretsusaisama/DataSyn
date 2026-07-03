"""Central registry mapping ``StrictModel`` subclasses to JSON Schema.

Every ``StrictModel`` defined in dataSyn registers itself at import time via
the ``@register_schema`` decorator. The registry is the single source of
truth for schema generation. CI asserts that the checked-in
``dataSyn/schemas/<name>.schema.json`` files match what the registry produces.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar

from dataSyn.schema.base import SchemaError, StrictModel

M = TypeVar("M", bound=StrictModel)

# Type -> name mapping. Module-level so all modules see the same registry.
_REGISTRY: dict[type[StrictModel], str] = {}
_NAME_TO_TYPE: dict[str, type[StrictModel]] = {}


def register_schema(name: str) -> Any:
    """Class decorator: register a ``StrictModel`` under ``name``.

    The name is used for the dumped JSON Schema file and for the runtime
    loader. Names must be unique across the package; a duplicate raises at
    import time so the conflict is caught at startup, not in production.
    """
    def decorator(cls: type[StrictModel]) -> type[StrictModel]:
        if not isinstance(cls, type) or not issubclass(cls, StrictModel):
            raise SchemaError(
                f"@register_schema({name!r}) can only decorate StrictModel "
                f"subclasses; got {cls!r}",
                model=name,
            )
        if name in _NAME_TO_TYPE and _NAME_TO_TYPE[name] is not cls:
            raise SchemaError(
                f"Duplicate schema name {name!r}: already registered as "
                f"{_NAME_TO_TYPE[name].__name__}, attempted re-register with "
                f"{cls.__name__}",
                model=name,
            )
        _REGISTRY[cls] = name
        _NAME_TO_TYPE[name] = cls
        return cls
    return decorator


def registered_models() -> list[type[StrictModel]]:
    """Return all registered model classes in a stable order."""
    return [_NAME_TO_TYPE[n] for n in sorted(_NAME_TO_TYPE)]


def iter_schemas() -> Iterator[tuple[str, type[StrictModel], dict[str, Any]]]:
    """Yield (name, model_class, json_schema) for every registered model."""
    for cls in registered_models():
        name = _REGISTRY[cls]
        yield name, cls, cls.model_json_schema()


def get_schema(name: str) -> dict[str, Any]:
    """Return the JSON Schema dict for a registered model name."""
    if name not in _NAME_TO_TYPE:
        raise SchemaError(
            f"Unknown schema {name!r}; registered: {sorted(_NAME_TO_TYPE)}",
            model=name,
        )
    return _NAME_TO_TYPE[name].model_json_schema()


def load_schema(name: str) -> type[StrictModel]:
    """Return the registered model class for a name."""
    if name not in _NAME_TO_TYPE:
        raise SchemaError(
            f"Unknown schema {name!r}; registered: {sorted(_NAME_TO_TYPE)}",
            model=name,
        )
    return _NAME_TO_TYPE[name]


def dump_schemas(out_dir: str | Path) -> list[Path]:
    """Write a JSON Schema file for every registered model under ``out_dir``.

    Returns the list of paths written. Existing files are overwritten. The
    output is deterministic: schemas are sorted by name and dumped with
    ``sort_keys=True, indent=2`` so CI diffs are stable.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, _cls, schema in iter_schemas():
        path = out / f"{name}.schema.json"
        path.write_text(
            json.dumps(schema, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


def assert_checked_in_schemas_match(out_dir: str | Path) -> list[str]:
    """Assert that checked-in schemas under ``out_dir`` match the registry.

    Returns the list of names whose schemas match. Raises ``SchemaError`` on
    the first mismatch with a structured diff. Used by CI to enforce the
    "schemas are checked in and current" contract.
    """
    out = Path(out_dir)
    matched: list[str] = []
    for name, _cls, schema in iter_schemas():
        path = out / f"{name}.schema.json"
        on_disk = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if on_disk is None:
            raise SchemaError(
                f"Checked-in schema missing for {name!r}; expected {path}",
                model=name,
                field="file",
                diff={"on_disk": None, "generated": schema},
            )
        if on_disk != schema:
            raise SchemaError(
                f"Checked-in schema out of date for {name!r}; "
                f"run `python -m dataSyn schema dump` to refresh",
                model=name,
                field="file",
                diff={"on_disk": on_disk, "generated": schema},
            )
        matched.append(name)
    return matched
