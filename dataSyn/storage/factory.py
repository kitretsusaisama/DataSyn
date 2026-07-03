"""Build a Storage backend from config.

Dispatches the ``storage.backend`` setting to one of:

- ``fake``     in-memory, for tests and CI without secrets.
- ``local``    POSIX filesystem, for single-host production and CI without
               secrets. Real atomic writes (``os.replace``), advisory locks
               via sidecar JSON files (with optional ``fcntl.flock`` on
               POSIX), conditional put via a sidecar version file.
- ``drive``    Google Drive, via the production plan Drive backend.
- ``r2``       Cloudflare R2 (S3-compatible), via the production plan R2
               backend.
"""
from __future__ import annotations

from typing import Any

from dataSyn.errors import FatalError
from dataSyn.storage.base import Storage
from dataSyn.storage.fake import FakeStorage


def build_storage(config: dict[str, Any]) -> Storage:
    """Build a Storage from the storage section of a config dict."""
    storage_cfg = config.get("storage", {}) or {}
    backend = str(storage_cfg.get("backend", "fake")).lower()
    root = str(storage_cfg.get("root", ".dataSyn/storage"))
    if backend == "fake":
        return FakeStorage()
    if backend == "local":
        from dataSyn.storage.local import LocalPOSIXStorage
        return LocalPOSIXStorage(root=root)
    if backend == "drive":
        from dataSyn.storage.drive import DriveStorage
        return DriveStorage(service_account_json=storage_cfg.get("drive_service_account_json"))
    if backend == "r2":
        from dataSyn.storage.r2 import R2Storage
        return R2Storage(
            bucket=str(storage_cfg.get("bucket", "")),
            account_id=storage_cfg.get("account_id"),
            access_key_id=storage_cfg.get("access_key_id"),
            secret_access_key=storage_cfg.get("secret_access_key"),
        )
    raise FatalError(f"Unknown storage backend: {backend!r}")
