"""Unit tests for dataSyn.selftest (5-step self-test)."""

from __future__ import annotations

import pytest

from dataSyn.selftest import all_ok, fail_summary, run_self_test
from dataSyn.storage.fake import FakeStorage

pytestmark = pytest.mark.unit


def test_self_test_all_pass_with_fake_storage(tmp_path) -> None:
    s = FakeStorage()
    cfg = tmp_path / "default.yaml"
    cfg.write_text("a: 1\n")
    results = run_self_test(s, config_path=cfg)
    assert all_ok(results), fail_summary(results)
    names = {r.name for r in results}
    assert names == {"read_manifest", "write_canary", "config_checksum", "load_embed_model", "generate_smoke"}


def test_self_test_fails_on_bad_storage() -> None:
    class BrokenStorage:
        def get(self, key: str):  # noqa: ARG002
            raise RuntimeError("boom")

        def put(self, key: str, data: bytes):  # noqa: ARG002
            raise RuntimeError("boom")

        def put_if_absent(self, key: str, data: bytes):  # noqa: ARG002
            raise RuntimeError("boom")

        def exists(self, key: str):  # noqa: ARG002
            raise RuntimeError("boom")

        def delete(self, key: str):  # noqa: ARG002
            raise RuntimeError("boom")

        def list(self, prefix: str):  # noqa: ARG002
            raise RuntimeError("boom")

        def put_lock(self, key: str, owner: str, ttl_s: int):  # noqa: ARG002
            raise RuntimeError("boom")

        def release_lock(self, key: str, owner: str):  # noqa: ARG002
            raise RuntimeError("boom")

    results = run_self_test(BrokenStorage())
    assert not all_ok(results)
    assert fail_summary(results).startswith("5 self-test step(s) FAILED") or fail_summary(results).count("FAILED") >= 1


def test_self_test_handlers_capture_failures() -> None:
    s = FakeStorage()
    results = run_self_test(s)
    for r in results:
        assert r.ok is True
        assert r.name
