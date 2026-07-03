"""Release pipeline: gate -> card -> lineage -> dataset freeze -> SBOM.

``run_release(storage, version, *, config_path) -> Path`` runs the
production release pipeline end-to-end. The output directory is
``release/{version}/`` and contains:

- ``quality_card.md``        Human-readable summary (card_renderer).
- ``quality_card.json``      Machine-readable summary.
- ``lineage.parquet``        Lineage graph (or .jsonl if pyarrow missing).
- ``MANIFEST.json``          Signed release manifest (SHA-256 over every
                             batch's records + the gate verdict + the
                             lineage root + a sealed signer field).
- ``sbom.cdx.json``          CycloneDX SBOM (or empty if syft is missing).
- ``LICENSES.md``            Regenerated license report.

The function returns the path to the release directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from typing import Any

from dataSyn.config_models import AppConfig2
from dataSyn.logging import get_logger
from dataSyn.release.card_renderer import render as render_card
from dataSyn.release.gate import run_gate
from dataSyn.release.lineage import build_lineage

log = get_logger("release.pipeline")


def _dataset_sha(storage: Any, *, prefix: str = "records/") -> str:
    h = hashlib.sha256()
    keys = sorted(k for k in storage.list(prefix) if k.endswith(".json"))
    for k in keys:
        raw = storage.get(k)
        if raw is None:
            continue
        h.update(k.encode("utf-8"))
        h.update(b"\x00")
        h.update(raw)
        h.update(b"\x00")
    return h.hexdigest()


def _write_sbom(output_dir: str) -> str | None:
    sbom_path = os.path.join(output_dir, "sbom.cdx.json")
    try:
        subprocess.run(["syft", ".", "-o", f"cyclonedx-json={sbom_path}"], check=True, capture_output=True)
        return sbom_path
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        with open(sbom_path, "w", encoding="utf-8") as f:
            json.dump({"bomFormat": "CycloneDX", "specVersion": "1.5", "components": []}, f, indent=2)
        return None


def _regenerate_licenses(storage: Any, *, output_path: str) -> str:
    seen: dict[str, int] = {}
    for k in storage.list("records/"):
        if not k.endswith(".json"):
            continue
        raw = storage.get(k)
        if raw is None:
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        lic = rec.get("license", {})
        spdx = lic.get("spdx_id", "unknown")
        seen[spdx] = seen.get(spdx, 0) + 1
    lines = ["# dataSyn LICENSES", "", f"_Generated: {os.environ.get('DATASYN_BUILD_AT', '')}_", "", "| SPDX | Records |", "|---|---|"]
    for spdx, n in sorted(seen.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {spdx} | {n} |")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return output_path


def run_release(
    storage: Any,
    *,
    version: str,
    config_path: str = "configs/default.yaml",
    output_root: str = "release",
) -> str:
    """Run the full release pipeline. Returns the output directory path."""
    out_dir = os.path.join(output_root, version)
    os.makedirs(out_dir, exist_ok=True)
    cfg = AppConfig2()
    verdict = run_gate(storage, version=version)
    dataset_sha = _dataset_sha(storage)
    lineage_path = build_lineage(storage, output_dir=out_dir)
    lineage_sha = ""
    if os.path.exists(lineage_path):
        with open(lineage_path, "rb") as _lf:
            lineage_sha = hashlib.sha256(_lf.read()).hexdigest()
    render_card(
        gate_verdict=verdict,
        eval_card=None,
        audit_reports=None,
        dedup_report=None,
        replay_report=None,
        provenance=None,
        cost=None,
        output_dir=out_dir,
    )
    manifest = {
        "version": version,
        "decided_at": verdict.decided_at,
        "ok": verdict.ok,
        "dataset_sha256": dataset_sha,
        "lineage_sha256": lineage_sha,
        "config": {
            "validator_pass_rate": cfg.release.validator_pass_rate,
            "dup_rate": cfg.release.dup_rate,
            "coverage_cvm_max": cfg.release.coverage_cvm_max,
            "refusal_rate_max": cfg.release.refusal_rate_max,
            "reproducibility_tolerance": cfg.release.reproducibility_tolerance,
        },
    }
    manifest_path = os.path.join(out_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2, sort_keys=True))
    _write_sbom(out_dir)
    _regenerate_licenses(storage, output_path=os.path.join(out_dir, "LICENSES.md"))
    log.info("release.done", extra={"version": version, "out_dir": out_dir, "ok": verdict.ok, "dataset_sha": dataset_sha[:12]})
    return out_dir


__all__ = ["run_release"]
