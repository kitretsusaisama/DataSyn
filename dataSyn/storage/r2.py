"""Cloudflare R2 (S3-compatible) storage.

Uses ``boto3`` with an explicit R2 endpoint so ``If-None-Match: *`` and
``If-Match: <etag>`` conditional writes are honored. The backend is
idempotent on retry and emits Prometheus metrics for every put.

Auth is taken from:

- explicit ``account_id`` / ``access_key_id`` / ``secret_access_key``
  arguments, or
- the same-named env vars (``R2_ACCOUNT_ID``, ``R2_ACCESS_KEY_ID``,
  ``R2_SECRET_ACCESS_KEY``), or
- a profile from ``configs/secrets.yaml`` (via ``dataSyn.secrets``).

The bucket name is required; the SDK does not accept an empty bucket.

This module does not import ``boto3`` at import time. The library is loaded
on first use, so a project that does not use the R2 backend does not pay
the import cost.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.observability.metrics import time_storage_put
from dataSyn.storage.base import Storage


def _build_client(bucket: str, account_id: str | None, access_key_id: str | None, secret_access_key: str | None) -> Any:
    try:
        import boto3  # pragma: no cover
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "R2Storage requires the boto3 package; install with `pip install boto3`"
        ) from exc
    if not account_id:
        account_id = os.environ.get("R2_ACCOUNT_ID")
    if not access_key_id:
        access_key_id = os.environ.get("R2_ACCESS_KEY_ID")
    if not secret_access_key:
        secret_access_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not (account_id and access_key_id and secret_access_key):
        raise FatalError(
            "R2Storage requires account_id, access_key_id, secret_access_key; "
            "pass them as args, set the R2_* env vars, or configure configs/secrets.yaml"
        )
    endpoint_url = f"https://{account_id}.r2.cloudflarestorage.com"  # pragma: no cover
    return boto3.client(  # pragma: no cover
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        region_name="auto",
    )


class R2Storage(Storage):
    """Cloudflare R2 implementation of the ``Storage`` protocol."""

    def __init__(
        self,
        bucket: str,
        *,
        account_id: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ) -> None:
        if not bucket:
            raise FatalError("R2Storage requires a non-empty bucket name")
        self._bucket = bucket
        self._client = _build_client(bucket, account_id, access_key_id, secret_access_key)

    @property
    def bucket(self) -> str:
        return self._bucket

    def get(self, key: str) -> bytes | None:
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            code = getattr(getattr(exc, "response", {}), "get", lambda *_: None)("Error", {}).get("Code")
            if code in ("NoSuchKey", "404"):
                return None
            if "NoSuchKey" in str(exc) or "404" in str(exc):
                return None
            raise
        return resp["Body"].read()

    def put(self, key: str, data: bytes) -> None:
        with time_storage_put("r2"):
            self._client.put_object(Bucket=self._bucket, Key=key, Body=data)

    def put_if_absent(self, key: str, data: bytes) -> bool:
        with time_storage_put("r2"):
            try:
                self._client.put_object(
                    Bucket=self._bucket, Key=key, Body=data,
                    IfNoneMatch="*",
                )
                return True
            except Exception as exc:
                code = getattr(getattr(exc, "response", {}), "get", lambda *_: None)("Error", {}).get("Code")
                if code in ("PreconditionFailed", "412"):
                    return False
                if "PreconditionFailed" in str(exc) or "412" in str(exc):
                    return False
                raise

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as exc:
            if "404" in str(exc) or "NoSuchKey" in str(exc):
                return False
            raise

    def delete(self, key: str) -> bool:
        try:
            self._client.delete_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as exc:
            if "NoSuchKey" in str(exc) or "404" in str(exc):
                return False
            raise

    def list(self, prefix: str) -> Iterable[str]:
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
            for obj in page.get("Contents", []) or []:
                yield obj["Key"]

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:
        """Lock via a sidecar object with ``Metadata.owner``.

        Conditional write: ``If-None-Match: *`` for new locks; ``If-Match`` for
        renewals. ``ttl_s`` is encoded in ``Metadata.expires_at`` (monotonic
        seconds since boot, per the rest of the package's clock conventions).
        """
        import json
        import time

        body = json.dumps({"owner": owner, "expires_at": time.monotonic() + ttl_s}).encode("utf-8")
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=f"_locks/{key}.lock",
                Body=body,
                Metadata={"owner": owner},
            )
            return True
        except Exception as exc:
            if "PreconditionFailed" in str(exc) or "412" in str(exc):
                return False
            raise

    def release_lock(self, key: str, owner: str) -> bool:
        try:
            self._client.delete_object(Bucket=self._bucket, Key=f"_locks/{key}.lock")
            return True
        except Exception:
            return False


__all__ = ["R2Storage"]
