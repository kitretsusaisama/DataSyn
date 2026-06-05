"""5-step self-test. Workers refuse to start on any failure."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dataSyn.cas import VersionedStore
from dataSyn.ids import record_id
from dataSyn.logging import get_logger
from dataSyn.storage.base import Storage

log = get_logger("selftest")


@dataclass(frozen=True)
class SelfTestResult:
    name: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


def _read_manifest(storage: Storage) -> SelfTestResult:
    try:
        store = VersionedStore(storage, "manifest/v0.json")
        vv = store.get()
        return SelfTestResult(
            name="read_manifest",
            ok=True,
            detail=f"version={vv.version if vv else 'absent'}",
        )
    except Exception as e:
        return SelfTestResult(name="read_manifest", ok=False, detail=str(e))


def _write_canary(storage: Storage) -> SelfTestResult:
    canary_id = record_id(
        record_type="sft",
        category="selftest",
        domain="selftest",
        canonical_prompt="selftest-canary",
        model_revision="selftest",
        prompt_template_id="selftest",
        prompt_seed=0,
    )
    canary_key = f"selftest/{canary_id}.json"
    try:
        if not storage.put_if_absent(canary_key, b'{"selftest": true}'):
            return SelfTestResult(name="write_canary", ok=True, detail="already exists")
        got = storage.get(canary_key)
        if got is None:
            return SelfTestResult(
                name="write_canary", ok=False, detail="read-after-write returned None"
            )
        return SelfTestResult(name="write_canary", ok=True, detail=f"key={canary_key}")
    except Exception as e:
        return SelfTestResult(name="write_canary", ok=False, detail=str(e))


def _checksum_config(config_path: Path) -> SelfTestResult:
    if not config_path.exists():
        return SelfTestResult(
            name="config_checksum", ok=True, detail="no config to checksum (skip)"
        )
    try:
        data = config_path.read_bytes()
        digest = hashlib.blake2b(data, digest_size=32).hexdigest()
        return SelfTestResult(
            name="config_checksum", ok=True, detail=digest[:16]
        )
    except Exception as e:
        return SelfTestResult(name="config_checksum", ok=False, detail=str(e))


def _load_embed_model(loader: Callable[[], bool] | None) -> SelfTestResult:
    if loader is None:
        return SelfTestResult(
            name="load_embed_model",
            ok=True,
            detail="no-op (Phase 0+ fake backend)",
        )
    try:
        ok = loader()
        return SelfTestResult(
            name="load_embed_model", ok=bool(ok), detail="" if ok else "loader returned False"
        )
    except Exception as e:
        return SelfTestResult(name="load_embed_model", ok=False, detail=str(e))


def _generate_smoke(generator: Callable[[], bool] | None) -> SelfTestResult:
    if generator is None:
        return SelfTestResult(
            name="generate_smoke", ok=True, detail="no-op (Phase 0+ fake backend)"
        )
    try:
        ok = generator()
        return SelfTestResult(
            name="generate_smoke", ok=bool(ok), detail="" if ok else "generator returned False"
        )
    except Exception as e:
        return SelfTestResult(name="generate_smoke", ok=False, detail=str(e))


def run_self_test(
    storage: Storage,
    *,
    config_path: Path | None = None,
    embed_loader: Callable[[], bool] | None = None,
    generator: Callable[[], bool] | None = None,
) -> list[SelfTestResult]:
    """Run all 5 self-test steps. Workers must not claim work if any !ok."""
    results: list[SelfTestResult] = [
        _read_manifest(storage),
        _write_canary(storage),
        _checksum_config(config_path or Path("configs/default.yaml")),
        _load_embed_model(embed_loader),
        _generate_smoke(generator),
    ]
    for r in results:
        if r.ok:
            log.info("selftest.ok", extra={"step": r.name, "detail": r.detail})
        else:
            log.error("selftest.fail", extra={"step": r.name, "detail": r.detail})
    return results


def all_ok(results: list[SelfTestResult]) -> bool:
    return all(r.ok for r in results)


def fail_summary(results: list[SelfTestResult]) -> str:
    fails = [r for r in results if not r.ok]
    if not fails:
        return "all 5 self-test steps OK"
    parts = [f"{r.name}: {r.detail}" for r in fails]
    return f"{len(fails)} self-test step(s) FAILED — " + "; ".join(parts)
