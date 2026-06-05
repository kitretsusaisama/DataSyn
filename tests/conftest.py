"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dataSyn.storage.fake import FakeStorage


@pytest.fixture
def fake_storage() -> FakeStorage:
    return FakeStorage()


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "dataSyn"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def default_config() -> dict[str, Any]:
    from dataSyn.config import load_config
    return load_config(Path("configs/default.yaml"))


@pytest.fixture
def build_storage_with(default_config: dict[str, Any]):
    """Factory: build a storage backend with optional override of `backend`."""
    from dataSyn.storage.factory import build_storage

    def _build(backend: str = "fake") -> Any:
        cfg = dict(default_config)
        cfg["storage"] = {"backend": backend, "root": "dataSyn"}
        return build_storage(cfg)

    return _build
