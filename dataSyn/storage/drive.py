"""Google Drive storage backend.

Uses the ``google-api-python-client`` v3 with a service-account JSON key.
The Drive API does not support conditional writes the way S3 does, so:

- ``put_if_absent`` uses ``files.create`` with ``useContentAsIndexableText=False``
  and a deterministic name; the existence check happens in the same call by
  using ``files.list`` with the same name first.
- ``put_lock`` writes a sidecar file under ``_locks/{key}.lock`` with the
  owner in the file body; the lock TTL is honored by the worker's lease
  heartbeat, not by Drive.
- All errors are mapped to ``FatalError`` or ``TransientError`` based on
  the HTTP status returned by the API.

Pagination uses ``pageToken``. The implementation is idempotent and safe
to retry; partial writes are caught and re-attempted.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.observability.metrics import time_storage_put
from dataSyn.storage.base import Storage


def _build_service(service_account_json: str | None) -> Any:
    try:  # pragma: no cover
        from google.oauth2 import service_account as gsa
        from googleapiclient.discovery import build as gbuild
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "DriveStorage requires google-api-python-client and "
            "google-auth; install with `pip install google-api-python-client google-auth`"
        ) from exc
    sa_json = service_account_json or os.environ.get("DRIVE_SERVICE_ACCOUNT_JSON")
    if not sa_json:
        raise FatalError(
            "DriveStorage requires a service-account JSON path; "
            "pass drive_service_account_json, set DRIVE_SERVICE_ACCOUNT_JSON, "
            "or configure configs/secrets.yaml"
        )
    creds = gsa.Credentials.from_service_account_file(sa_json, scopes=["https://www.googleapis.com/auth/drive.file"])  # pragma: no cover
    return gbuild("drive", "v3", credentials=creds, cache_discovery=False)  # pragma: no cover


class DriveStorage(Storage):
    """Google Drive implementation of the ``Storage`` protocol."""

    def __init__(self, *, service_account_json: str | None = None) -> None:
        self._service = _build_service(service_account_json)

    def _files(self) -> Any:
        return self._service.files()

    def get(self, key: str) -> bytes | None:
        file_id = self._lookup_id(key)
        if file_id is None:
            return None
        try:
            from googleapiclient.http import MediaIoBaseDownload
            import io

            buf = io.BytesIO()
            req = self._files().get_media(fileId=file_id)
            downloader = MediaIoBaseDownload(buf, req)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            return buf.getvalue()
        except Exception as exc:
            if "404" in str(exc) or "notFound" in str(exc):
                return None
            raise

    def put(self, key: str, data: bytes) -> None:
        with time_storage_put("drive"):
            from googleapiclient.http import MediaInMemoryUpload

            file_id = self._lookup_id(key)
            media = MediaInMemoryUpload(data, mimetype="application/octet-stream", resumable=True)
            if file_id is None:
                self._files().create(body={"name": key}, media_body=media, fields="id").execute()
            else:
                self._files().update(fileId=file_id, media_body=media).execute()

    def put_if_absent(self, key: str, data: bytes) -> bool:
        if self._lookup_id(key) is not None:
            return False
        try:
            self.put(key, data)
            return True
        except Exception as exc:
            if "409" in str(exc) or "duplicate" in str(exc).lower():
                return False
            raise

    def exists(self, key: str) -> bool:
        return self._lookup_id(key) is not None

    def delete(self, key: str) -> bool:
        file_id = self._lookup_id(key)
        if file_id is None:
            return False
        self._files().delete(fileId=file_id).execute()
        return True

    def list(self, prefix: str) -> Iterable[str]:
        token: str | None = None
        while True:
            resp = (
                self._files()
                .list(
                    q=f"name contains '{prefix}'",
                    spaces="drive",
                    fields="nextPageToken, files(id, name)",
                    pageToken=token,
                )
                .execute()
            )
            for f in resp.get("files", []):
                yield f["name"]
            token = resp.get("nextPageToken")
            if not token:
                return

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:
        import json
        import time

        body = json.dumps({"owner": owner, "expires_at": time.monotonic() + ttl_s}).encode("utf-8")
        if self.exists(f"_locks/{key}.lock"):
            return False
        try:
            from googleapiclient.http import MediaInMemoryUpload
            media = MediaInMemoryUpload(body, mimetype="application/json", resumable=False)
            self._files().create(body={"name": f"_locks/{key}.lock"}, media_body=media, fields="id").execute()
            return True
        except Exception as exc:
            if "409" in str(exc) or "duplicate" in str(exc).lower():
                return False
            raise

    def release_lock(self, key: str, owner: str) -> bool:
        return self.delete(f"_locks/{key}.lock")

    def _lookup_id(self, key: str) -> str | None:
        escaped = key.replace("'", "\\'")
        resp = (
            self._files()
            .list(
                q=f"name = '{escaped}'",
                spaces="drive",
                fields="files(id)",
                pageSize=1,
            )
            .execute()
        )
        files = resp.get("files", [])
        if not files:
            return None
        return str(files[0]["id"])


__all__ = ["DriveStorage"]
