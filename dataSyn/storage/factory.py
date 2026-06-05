"""Build a Storage backend from config."""

from __future__ import annotations

from typing import Any

from dataSyn.errors import FatalError
from dataSyn.storage.base import Storage
from dataSyn.storage.fake import FakeStorage


def build_storage(config: dict[str, Any]) -> Storage:
    """Build a Storage from the 'storage' section of a config dict."""
    backend = str(config.get("storage", {}).get("backend", "fake")).lower()
    if backend == "fake":
        return FakeStorage()
    if backend == "drive":
        from dataSyn.storage.drive import DriveStorage
        return DriveStorage()
    if backend == "r2":
        from dataSyn.storage.r2 import R2Storage
        return R2Storage()
    raise FatalError(f"Unknown storage backend: {backend!r}")
