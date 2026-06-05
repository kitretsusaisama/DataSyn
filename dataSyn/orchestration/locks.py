"""Legacy lock-file helpers. DEPRECATED — use manifest CAS for batch ownership.

These helpers remain only because the operations runbook references a "lock
file" abstraction in the older `deep-research-report*.md` notes. The
production system uses Manifest CAS exclusively; do not add new callers.
"""

from __future__ import annotations

from dataSyn.errors import FatalError


def acquire_lock(*_args: object, **_kwargs: object) -> None:
    raise FatalError(
        "File-flag locks are removed. Use dataSyn.orchestration.manifest.Manifest.claim "
        "for batch ownership (CAS-protected)."
    )


def release_lock(*_args: object, **_kwargs: object) -> None:
    raise FatalError(
        "File-flag locks are removed. Use the manifest state machine."
    )
