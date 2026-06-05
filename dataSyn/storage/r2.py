"""Cloudflare R2 storage backend. Stub for Phase 0+, implemented in Phase 3."""

from __future__ import annotations

from dataSyn.errors import FatalError

_UNSUPPORTED = "R2Storage is not yet implemented; use storage='fake' for Phase 0+. " \
    "R2 implementation lands in Phase 3 (dedup + curriculum + R2 cutover)."


class R2Storage:
    """Stub. Will use boto3 S3-compatible client against R2 endpoint in Phase 3."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise FatalError(_UNSUPPORTED)

    def get(self, key: str) -> bytes | None:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def put(self, key: str, data: bytes) -> None:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def put_if_absent(self, key: str, data: bytes) -> bool:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def exists(self, key: str) -> bool:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def delete(self, key: str) -> bool:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def list(self, prefix: str) -> list[str]:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)

    def release_lock(self, key: str, owner: str) -> bool:  # pragma: no cover - stub
        raise FatalError(_UNSUPPORTED)
