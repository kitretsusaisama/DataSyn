"""Per-tier coverage gate.

The stock ``coverage`` tool only supports a single ``--fail-under``. The
production plan requires two tiers:

- ``core`` (ids, journal, fsm, cas, control_plane, errors, circuit, bulkhead,
  storage protocol + all 4 backends, validate, eval L1+L2, audit,
  observability/metrics+traces, secrets, schema) must hit **90%**.
- ``noncore`` (orchestration, pipeline, train, agent, dedup, curriculum,
  models, release, replay, provenance, license, utils) must hit **60%**.

This script reads ``pyproject.toml`` for the lists and thresholds, runs
``coverage report`` against each tier, and exits non-zero if either tier
fails.

Run via ``make coverage`` (added in the Makefile) or directly:

    python scripts/check_coverage.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"


def _parse_tool_coverage() -> tuple[list[str], list[str], int, int]:
    """Extract the core/noncore lists and thresholds from ``pyproject.toml``."""
    text = PYPROJECT.read_text(encoding="utf-8")

    def block(name: str) -> str:
        m = re.search(rf"\b{name}\s*=\s*\[(.*?)\]", text, re.DOTALL)
        if not m:
            return ""
        return m.group(1)

    def parse_list(body: str) -> list[str]:
        out: list[str] = []
        for line in body.splitlines():
            line = line.strip().rstrip(",").strip()
            if not line:
                continue
            if line.startswith('"') and line.endswith('"'):
                out.append(line[1:-1])
        return out

    core = parse_list(block("core"))
    noncore = parse_list(block("noncore"))

    def parse_pct(name: str, default: int) -> int:
        m = re.search(rf"\b{name}\s*=\s*(\d+)", text)
        return int(m.group(1)) if m else default

    return core, noncore, parse_pct("fail_under_core", 90), parse_pct("fail_under_noncore", 60)


def _coverage_percent(paths: list[str]) -> float:
    """Run ``coverage report`` and return the TOTAL percent for the given paths."""
    if not paths:
        return 100.0
    cmd = [
        sys.executable, "-m", "coverage", "report",
        "--include", ",".join(paths),
        "--skip-empty",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    # Accept rc in {0, 1, 2}. coverage report returns 2 when the global
    # ``--fail-under`` fires; we still want the per-tier TOTAL line in the
    # output. The per-tier threshold is enforced in main(), not here.
    if result.returncode not in (0, 1, 2):
        print(result.stdout, file=sys.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(f"coverage report failed: rc={result.returncode}")
    for line in result.stdout.splitlines():
        if line.strip().startswith("TOTAL"):
            parts = line.split()
            for token in parts:
                if token.endswith("%"):
                    return float(token.rstrip("%"))
    return 0.0


def main() -> int:
    core, noncore, threshold_core, threshold_noncore = _parse_tool_coverage()
    print(f"core paths:    {len(core)} (threshold {threshold_core}%)")
    print(f"noncore paths: {len(noncore)} (threshold {threshold_noncore}%)")
    core_pct = _coverage_percent(core)
    noncore_pct = _coverage_percent(noncore)
    print(f"core coverage:    {core_pct:.1f}%")
    print(f"noncore coverage: {noncore_pct:.1f}%")
    failed = False
    if core_pct < threshold_core:
        print(f"FAIL: core coverage {core_pct:.1f}% < {threshold_core}%", file=sys.stderr)
        failed = True
    if noncore_pct < threshold_noncore:
        print(f"FAIL: noncore coverage {noncore_pct:.1f}% < {threshold_noncore}%", file=sys.stderr)
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
