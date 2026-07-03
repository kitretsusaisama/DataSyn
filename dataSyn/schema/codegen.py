"""Build-time schema generator.

Run via ``python -m dataSyn schema dump`` (added in this plan) or directly
via ``python -m dataSyn.schema.codegen``. Writes JSON Schema files to
``dataSyn/schemas/`` for every registered ``StrictModel``.

Also exposes a ``verify_checked_in`` helper used by CI to assert that the
checked-in schemas are current. Drift between code and schemas fails the
``schema-check`` CI job.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dataSyn.schema.base import SchemaError
from dataSyn.schema.registry import (
    assert_checked_in_schemas_match,
    dump_schemas,
    iter_schemas,
)

DEFAULT_OUT = Path("dataSyn/schemas")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 on schema drift."""
    parser = argparse.ArgumentParser(
        prog="dataSyn.schema.codegen",
        description="Generate / verify JSON Schemas for every StrictModel.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump", help="Write schemas to the package directory.")
    p_dump.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help="Output directory (default: dataSyn/schemas).",
    )

    p_verify = sub.add_parser("verify", help="Assert checked-in schemas match the registry.")
    p_verify.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help="Schema directory to verify (default: dataSyn/schemas).",
    )

    args = parser.parse_args(argv)

    if args.cmd == "dump":
        written = dump_schemas(args.out)
        for path in written:
            print(f"wrote {path}")
        return 0

    if args.cmd == "verify":
        try:
            matched = assert_checked_in_schemas_match(args.out)
        except SchemaError as exc:
            print(f"schema drift: {exc.message}", file=sys.stderr)
            if exc.diff is not None:
                import json
                print(json.dumps(exc.diff, indent=2, sort_keys=True), file=sys.stderr)
            return 1
        for name in matched:
            print(f"ok {name}")
        return 0

    parser.error(f"unknown subcommand: {args.cmd}")
    return 2  # unreachable


__all__ = ["DEFAULT_OUT", "iter_schemas", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
