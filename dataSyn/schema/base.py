"""``StrictModel``: the only ``pydantic.BaseModel`` subclass allowed in dataSyn.

Every record, manifest, journal, control, eval, train, and release object is
a ``StrictModel``. The config below is non-negotiable:

- ``extra='forbid'``            Unknown fields raise ``SchemaError``.
- ``frozen=True``               Mutation raises ``ValidationError``.
- ``str_strip_whitespace=True`` String inputs are stripped.
- ``populate_by_name=True``     Aliases and field names both work.
- ``ser_json_bytes='base64'``   ``bytes`` round-trip through JSON safely.

``validate_io`` is a decorator that re-validates every argument and the return
value through the model class. It re-raises a typed ``SchemaError`` carrying
a structured diff so a CI failure points exactly at the offending field.
"""
from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel as _PydanticBaseModel
from pydantic import ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic import JsonValue as _PydanticJsonValue

from dataSyn.errors import DataSynError, ErrorClass

# Re-export ``BaseModel`` as an alias for the *pydantic* class so callers can
# keep writing ``BaseModel`` and get the right import. This avoids a circular
# dep on dataSyn.schema.registry (which imports StrictModel at module load).
BaseModel = _PydanticBaseModel
Field = Field
field_validator = field_validator
model_validator = model_validator
JsonValue = _PydanticJsonValue

F = TypeVar("F", bound=Callable[..., Any])
M = TypeVar("M", bound="StrictModel")


class SchemaError(DataSynError):
    """Raised when an I/O boundary fails strict validation.

    Carries the model class name, the path to the offending field, and a
    structured diff so the failure is debuggable without a stack trace.
    """

    error_class = ErrorClass.PERMANENT_SCHEMA
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        field: str | None = None,
        diff: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        ctx: dict[str, Any] = dict(context or {})
        if model is not None:
            ctx["model"] = model
        if field is not None:
            ctx["field"] = field
        if diff is not None:
            ctx["diff"] = diff
        super().__init__(message, context=ctx)
        self.model = model
        self.field = field
        self.diff = diff

    @classmethod
    def from_validation(
        cls,
        exc: ValidationError,
        *,
        model: str | None = None,
    ) -> "SchemaError":
        """Build a SchemaError from a pydantic ``ValidationError``.

        The error is a compact, machine-readable diff: for each error in the
        validation result, we keep the loc tuple, type, msg, and input.
        """
        diff: dict[str, Any] = {
            "errors": [
                {
                    "loc": list(e.get("loc", ())),
                    "type": e.get("type", "unknown"),
                    "msg": e.get("msg", ""),
                    "input": _safe_input(e.get("input")),
                }
                for e in exc.errors()
            ],
            "count": exc.error_count(),
        }
        first = exc.errors()[0] if exc.errors() else {}
        first_loc = ".".join(str(p) for p in first.get("loc", ())) or None
        return cls(
            f"Schema validation failed for {model or '<unknown>'}: "
            f"{first.get('msg', 'unknown error')}",
            model=model,
            field=first_loc,
            diff=diff,
        )


def _safe_input(value: Any) -> Any:
    """Coerce unknown inputs (e.g. arbitrary objects) to a JSON-safe form for diffs."""
    try:
        import json
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


class StrictModel(BaseModel):
    """The only ``BaseModel`` subclass allowed in dataSyn.

    The config is enforced globally. If you need a non-strict model for
    computation-internal use, do not use this base; use ``pydantic.BaseModel``
    directly and keep the instance off every I/O boundary.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        populate_by_name=True,
        ser_json_bytes="base64",
        validate_assignment=True,
        use_enum_values=True,
        arbitrary_types_allowed=False,
    )


def _coerce_to_model(
    annotation: Any,
    value: Any,
    *,
    arg_name: str,
    func_name: str,
) -> Any:
    """Coerce ``value`` to ``annotation`` if it's a ``StrictModel`` subclass.

    Accepts:
    - An instance of the model (returned unchanged).
    - A ``dict`` (validated through the model).
    - A JSON string (validated through ``model_validate_json``).
    - Anything else (returned unchanged; let the type checker handle it).
    """
    if not isinstance(annotation, type) or not issubclass(annotation, StrictModel):
        return value
    if isinstance(value, annotation):
        return value
    if isinstance(value, dict):
        try:
            return annotation.model_validate(value)
        except ValidationError as exc:
            raise SchemaError.from_validation(
                exc,
                model=annotation.__name__,
            ) from exc
    if isinstance(value, str):
        try:
            return annotation.model_validate_json(value)
        except ValidationError as exc:
            raise SchemaError.from_validation(
                exc,
                model=annotation.__name__,
            ) from exc
    raise SchemaError(
        f"Argument {arg_name!r} of {func_name!r} expected "
        f"{annotation.__name__} (or dict/JSON), got {type(value).__name__}",
        model=annotation.__name__,
        field=arg_name,
    )


def validate_io(*, strict: bool = True) -> Callable[[F], F]:
    """Decorator that re-validates I/O at the function boundary.

    For every parameter whose annotation is a ``StrictModel`` subclass, the
    argument is coerced from a dict/JSON if needed and re-validated. The
    return value is validated the same way. ``ValidationError`` is converted
    to ``SchemaError`` so the caller sees a typed, structured error.

    Set ``strict=False`` to skip re-validation (only useful for hot paths
    where the caller has already validated).
    """
    def decorator(func: F) -> F:
        sig = inspect.signature(func)
        params = sig.parameters
        # Resolve forward-reference-style annotations (PEP 563 ``from
        # __future__ import annotations``) so the coercion step sees the
        # actual class, not the string name.
        try:
            resolved_hints = typing.get_type_hints(func)
        except Exception:
            resolved_hints = {}

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not strict:
                return func(*args, **kwargs)
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            for name, value in list(bound.arguments.items()):
                if name not in params:
                    continue
                ann = resolved_hints.get(name, params[name].annotation)
                if ann is inspect.Parameter.empty:
                    continue
                bound.arguments[name] = _coerce_to_model(
                    ann, value, arg_name=name, func_name=func.__qualname__,
                )
            result = func(*bound.args, **bound.kwargs)
            ret_ann = resolved_hints.get("return", sig.return_annotation)
            if ret_ann is not inspect.Signature.empty and ret_ann is not None:
                if isinstance(ret_ann, type) and issubclass(ret_ann, StrictModel):
                    if not isinstance(result, ret_ann):
                        if isinstance(result, dict):
                            try:
                                result = ret_ann.model_validate(result)
                            except ValidationError as exc:
                                raise SchemaError.from_validation(
                                    exc, model=ret_ann.__name__,
                                ) from exc
                        elif isinstance(result, str):
                            try:
                                result = ret_ann.model_validate_json(result)
                            except ValidationError as exc:
                                raise SchemaError.from_validation(
                                    exc, model=ret_ann.__name__,
                                ) from exc
                        else:
                            raise SchemaError(
                                f"Return value of {func.__qualname__!r} expected "
                                f"{ret_ann.__name__}, got {type(result).__name__}",
                                model=ret_ann.__name__,
                            )
            return result
        return wrapper  # type: ignore[return-value]
    return decorator
