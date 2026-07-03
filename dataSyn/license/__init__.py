"""License enforcement at load time.

``LicensePolicy`` is a strict model (in ``dataSyn.models_schemas``). The
``enforce(record)`` function raises ``LicenseError`` on violation. CI
asserts every record in the smoke run passes the policy.
"""
from __future__ import annotations

from dataSyn.errors import LicenseError
from dataSyn.models_schemas import LicensePolicy
from dataSyn.logging import get_logger

log = get_logger("license")


def load_policy(allowlist: list[str] | None = None, denied_flags: list[str] | None = None) -> LicensePolicy:
    return LicensePolicy(
        allowlist=allowlist or ["apache-2.0", "mit", "qwen-pp", "public-domain", "cc-by-4.0"],
        denied_flags=denied_flags or ["gemma-tou", "no-derivatives"],
        per_dataset_overrides={},
    )


def enforce(record: dict[str, Any], policy: LicensePolicy | None = None) -> None:
    """Raise ``LicenseError`` if ``record`` violates ``policy``."""
    p = policy or load_policy()
    lic = record.get("license", {})
    if not isinstance(lic, dict):
        raise LicenseError("record has no license", context={"record_id": record.get("id", "<unknown>")})
    spdx = lic.get("spdx_id", "")
    flags = list(lic.get("flags", []))
    if spdx and spdx not in p.allowlist and p.allowlist:
        raise LicenseError(
            f"license {spdx!r} not in allowlist",
            context={"record_id": record.get("id", "<unknown>"), "spdx": spdx, "allowlist": p.allowlist},
        )
    for flag in flags:
        if flag in p.denied_flags:
            raise LicenseError(
                f"license flag {flag!r} is denied",
                context={"record_id": record.get("id", "<unknown>"), "flag": flag},
            )


__all__ = ["LicensePolicy", "enforce", "load_policy"]
