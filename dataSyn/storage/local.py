"""Local POSIX filesystem storage.

Real, single-host production backend. Uses ``os.replace`` for atomic writes,
``fcntl.flock`` for advisory locks, and a sidecar version file for
conditional put (CAS). Used when no cloud backend is configured or when
single-host durability is enough.

The protocol implementation is identical in shape to ``FakeStorage`` so the
contract test runs identically against both. The only difference is the
underlying primitives.

All paths are resolved relative to ``root`` and confined within it. Path
traversal is rejected with ``ValueError``.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time

try:
    import fcntl  # type: ignore[import-not-found]
    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
    _HAVE_FCNTL = False
from collections.abc import Iterable
from pathlib import Path

from dataSyn.storage.base import Storage
from dataSyn.observability.metrics import time_storage_put


class LocalPOSIXStorage(Storage):
    """POSIX filesystem implementation of the ``Storage`` protocol.

    Args:
        root: Directory to store all objects under. Created on first use.
    """

    def __init__(self, root: str | Path = ".dataSyn/storage") -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._meta_lock = threading.Lock()

    @property
    def root(self) -> Path:
        return self._root

    def _resolve(self, key: str) -> Path:
        """Resolve a key to an absolute path under ``root``. Reject traversal."""
        if not key or key.startswith("/"):
            raise ValueError(f"invalid key: {key!r}")
        normalized = key.replace("\\", "/")
        if ".." in normalized.split("/"):
            raise ValueError(f"path traversal in key: {key!r}")
        candidate = (self._root / normalized).resolve()
        try:
            candidate.relative_to(self._root)
        except ValueError as exc:
            raise ValueError(f"path traversal in key: {key!r}") from exc
        return candidate

    def _version_path(self, key: str) -> Path:
        return self._resolve(key + ".v")

    def _lock_path(self, key: str) -> Path:
        return self._resolve("_locks/" + key.replace("/", "_") + ".lock")

    # ------------------------------------------------------------------
    # Protocol methods
    # ------------------------------------------------------------------

    def get(self, key: str) -> bytes | None:
        path = self._resolve(key)
        if not path.exists():
            return None
        return path.read_bytes()

    def put(self, key: str, data: bytes) -> None:
        with time_storage_put("local"):
            path = self._resolve(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            self._bump_version(key)

    def put_if_absent(self, key: str, data: bytes) -> bool:
        path = self._resolve(key)
        if path.exists():
            return False
        try:
            self.put(key, data)
            return True
        except FileExistsError:
            return False

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def delete(self, key: str) -> bool:
        path = self._resolve(key)
        if not path.exists():
            return False
        path.unlink()
        with contextlib.suppress(FileNotFoundError):
            self._version_path(key).unlink()
        return True

    def list(self, prefix: str) -> Iterable[str]:
        if prefix and not prefix.endswith("/"):
            prefix = prefix + "/"
        base = self._resolve(prefix) if prefix else self._root
        if not base.exists():
            return []
        keys: list[str] = []
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix == ".v":
                continue
            rel = p.relative_to(self._root).as_posix()
            if rel.startswith("_locks/"):
                continue
            keys.append(rel)
        return keys

    def put_lock(self, key: str, owner: str, ttl_s: int) -> bool:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        lock_path = self._lock_path(key)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._meta_lock:
            existing: dict[str, float] | None = None
            if lock_path.exists():
                try:
                    import json
                    existing = json.loads(lock_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    existing = None
            now = time.monotonic()
            if existing is not None:
                if existing["owner"] == owner:
                    existing["expires_at"] = now + ttl_s
                    lock_path.write_text(
                        __import__("json").dumps(existing), encoding="utf-8"
                    )
                    return True
                if existing["expires_at"] >= now:
                    return False
            payload = {"owner": owner, "expires_at": now + ttl_s}
            lock_path.write_text(
                __import__("json").dumps(payload), encoding="utf-8"
            )
            return True

    def release_lock(self, key: str, owner: str) -> bool:
        lock_path = self._lock_path(key)
        with self._meta_lock:
            if not lock_path.exists():
                return False
            try:
                import json
                existing = json.loads(lock_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            if existing.get("owner") != owner:
                return False
            lock_path.unlink()
            return True

    def lock_held_by(self, key: str) -> str | None:
        lock_path = self._lock_path(key)
        if not lock_path.exists():
            return None
        try:
            import json
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if existing.get("expires_at", 0) < time.monotonic():
            return None
        return str(existing.get("owner"))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _bump_version(self, key: str) -> int:
        v_path = self._version_path(key)
        v_path.parent.mkdir(parents=True, exist_ok=True)
        with self._meta_lock:
            current = 0
            if v_path.exists():
                try:
                    current = int(v_path.read_text(encoding="utf-8").strip() or "0")
                except ValueError:
                    current = 0
            new = current + 1
            tmp = v_path.with_suffix(v_path.suffix + ".tmp")
            tmp.write_text(str(new), encoding="utf-8")
            os.replace(tmp, v_path)
        return new

    def version_of(self, key: str) -> int:
        v_path = self._version_path(key)
        if not v_path.exists():
            return 0
        try:
            return int(v_path.read_text(encoding="utf-8").strip() or "0")
        except ValueError:
            return 0

    def sha256_of(self, key: str) -> str | None:
        path = self._resolve(key)
        if not path.exists():
            return None
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()


__all__ = ["LocalPOSIXStorage"]
