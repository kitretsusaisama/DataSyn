"""License audit. Enforce the allowlist; assert no disallowed records in training export."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from dataSyn.errors import LicenseError


@dataclass
class LicenseReport:
    record_count: int = 0
    license_mix: dict[str, int] = field(default_factory=dict)
    denied_in_dataset: int = 0
    denied_records: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_license(
    records: Iterable[dict[str, Any]],
    *,
    allowlist: set[str] | None = None,
    denied_flags: set[str] | None = None,
) -> LicenseReport:
    """Count license_flags across records. Flag any record with a denied flag."""
    allow = allowlist or {"apache-2.0", "mit", "qwen-pp", "public-domain"}
    denied = denied_flags or {"gemma-tou"}
    counter: Counter[str] = Counter()
    denied_records: list[str] = []
    n = 0
    for r in records:
        n += 1
        flags = set(r.get("license_flags", []) or [])
        for f in flags:
            counter[str(f)] += 1
        if flags & denied:
            denied_records.append(str(r.get("id", "<unknown>")))
    return LicenseReport(
        record_count=n,
        license_mix=dict(counter),
        denied_in_dataset=len(denied_records),
        denied_records=denied_records,
        extra={"allowlist": sorted(allow), "denied": sorted(denied)},
    )


def assert_allowlist(
    records: Iterable[dict[str, Any]],
    *,
    allowlist: set[str],
    denied_flags: set[str] | None = None,
) -> None:
    """Raise LicenseError if any record has a denied license flag.

    This is the gate that protects G5 (no disallowed rows in training export).
    """
    denied = denied_flags or set()
    for r in records:
        flags = set(r.get("license_flags", []) or [])
        if denied and (flags & denied):
            raise LicenseError(
                f"record {r.get('id')!r} has denied license flag(s): {sorted(flags & denied)}",
                context={"record_id": r.get("id"), "flags": sorted(flags & denied)},
            )
        if not (flags & allowlist):
            raise LicenseError(
                f"record {r.get('id')!r} has no allowed license flag; flags={sorted(flags)}",
                context={"record_id": r.get("id"), "flags": sorted(flags), "allowlist": sorted(allowlist)},
            )


def filter_for_training(
    records: Iterable[dict[str, Any]],
    *,
    allowlist: set[str],
    denied_flags: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return only records whose license flags pass the allowlist and have no denied flags."""
    denied = denied_flags or set()
    out: list[dict[str, Any]] = []
    for r in records:
        flags = set(r.get("license_flags", []) or [])
        if denied and (flags & denied):
            continue
        if not (flags & allowlist):
            continue
        out.append(r)
    return out
