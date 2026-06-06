# dataSyn

> **Colab-orchestrated synthetic dataset factory + QLoRA training + agent runtime.**
> Production-grade distributed: pause/play, collision-proof, error-proof, no bias, no bluff, always-evaluate.

[![CI](https://github.com/anomalyco/dataSyn/actions/workflows/ci.yml/badge.svg)](https://github.com/anomalyco/dataSyn/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

## Quickstart (Colab)

```python
# Cell 1 — clone & install
!git clone https://github.com/anomalyco/dataSyn.git
%cd dataSyn
!pip install -e ".[dev,notebook]"

# Cell 2 — self-test on the in-memory fake backend
!python -m dataSyn selftest

# Cell 3 — Phase 0+ smoke run (50 hand-written tasks, no GPU needed)
!python -m dataSyn worker --config configs/default.yaml --worker-id colab-w1 --storage fake --smoke 50

# Cell 4 — chaos suite (must be green to merge)
!python -m dataSyn chaos run --suite phase0

# Cell 5 — bias audit on the smoke output
!python -m dataSyn audit bias --input audit/smoke.jsonl --report-json audit/bias-smoke.json
```

That's it. No GPU, no model downloads, no credentials. The whole pipeline runs on the in-memory **fake backend** in < 30 seconds.

## What's in the box (Phase 0+)

| Component | What it does | Status |
|---|---|---|
| Content-addressable IDs (blake2b) | Same content → same ID; storage rejects duplicate writes | ✅ |
| Write-ahead journal | Crash mid-write → no data loss on resume | ✅ |
| Manifest FSM (PENDING→CLAIMED→RUNNING→DONE/FAILED/POISONED) | Single source of truth for batch ownership | ✅ |
| Optimistic concurrency (CAS) on manifest | Two workers, same batch → exactly one wins | ✅ |
| Control plane (RUN/PAUSE/DRAIN) | Pause within one record; idempotent resume | ✅ |
| Circuit breakers + bulkheads | Downstream failures degrade gracefully, never silently | ✅ |
| 5-step self-test | Worker refuses to start with broken storage/config/models | ✅ |
| Storage protocol + fake backend + Drive/R2 stubs | Same interface; swap backends without code change | ✅ |
| Validate (L1: schema, length, repetition) | Syntactic guard at write time | ✅ |
| Eval (L1+L2; L3–L6 stubbed with interfaces) | Multi-layer always-evaluate pipeline | ✅ |
| Audit CLI (bias CVM, model entropy, refusal, length drift) | Weekly bias report, version-diffs | ✅ |
| Property tests (hypothesis) | FSM invariants, journal replay convergence | ✅ |
| Chaos tests on fake backend | kill-during-write, two-workers-same-batch, clock skew, … | ✅ |
| Golden tests | Fixed seed → exact-match counts | ✅ |
| CI (lint + type + bandit + pip-audit + pytest) | Green required to merge | ✅ |

## The 10 non-negotiable guarantees (G1–G10)

| # | Property | Enforced by |
|---|---|---|
| G1 | No duplicate records ever | Content-addressable IDs + `If-None-Match: *` |
| G2 | No silent data loss | Write-ahead journal + checkpoint-before-ack |
| G3 | All metrics reproducible from raw logs | Logs are the source of truth |
| G4 | Every record traceable to model rev + prompt template + seed | Provenance stamped at generation |
| G5 | License flags on every record; training cannot include disallowed rows | Allowlist at load, CI-gated |
| G6 | Pause stops new work within one record; resume leaves no gap or overlap | Control plane + CAS + journal replay |
| G7 | Bias audited weekly | Coverage CVM, model entropy, length drift, refusal rate, difficulty κ |
| G8 | Trained model evaluated on fixed held-out before release | Eval gate |
| G9 | Same seed → byte-identical generations (±hardware tolerance) | Pinned seeds + revisions + stored generation config |
| G10 | No silent error swallowing | Typed exceptions + DLQ + circuit-breaker metrics |

## Status & roadmap

| Phase | Scope | Exit gate | Status |
|---|---|---|---|
| **0+ Foundations+** | IDs, journal, FSM, CAS, control plane, errors, circuit, self-test, fake storage, validate L1, eval L1+L2, audit CLI, property/chaos/golden tests | G1–G10 enforced via tests on fake backend; chaos suite green | ✅ **Ready** |
| 1 Single-worker MVP | 10k samples, real Qwen + Phi on Colab T4 | Golden exact-match, pause ≤ 30s | ⏳ Pending |
| 2 Multi-model + multi-worker | 100k, Gemma added, debate step | Two-workers-same-batch → no dup | ⏳ Pending |
| 3 Dedup + curriculum + R2 | 300k, FAISS dedup, difficulty labels | CVM < 0.3, refusal < 5%, κ > 0.4 | ⏳ Pending |
| 4 Training v1 | QLoRA SFT + DPO on Qwen2.5-3B | ≥ 2/3 lift on GSM8K/MATH/HumanEval | ⏳ Pending |
| 5 Agent full toolset | shell, python, http, github, files, search | Sandbox-escape green | ⏳ Pending |
| 6 1M + hardening | 1M samples, dashboard, ops runbook, release artifact | Load + soak clean, full quality card | ⏳ Pending |

## Documentation

- **[Design](docs/DESIGN.md)** — architecture, schemas, guarantees, full roadmap
- **[Operations](docs/OPERATIONS.md)** — bootstrap, run, pause, recover, chaos, release
- **[Licenses](docs/LICENSES.md)** — generated per release, do not hand-edit

Earlier research notes (`deep-research-report*.md`) are preserved for reference; the design doc above supersedes them.

## Repository layout

```
dataSyn/
├── README.md                  ← you are here
├── pyproject.toml             ← installable package
├── Makefile                   ← install, test, lint, typecheck, audit, chaos
├── configs/                   ← default.yaml, control.yaml, pin.yaml, …
├── dataSyn/                   ← the package (import as `import dataSyn`)
│   ├── ids.py journal.py fsm.py cas.py control_plane.py
│   ├── errors.py circuit.py bulkhead.py selftest.py
│   ├── config.py logging.py cli.py
│   ├── storage/   ← base + fake + drive + r2 + factory
│   ├── validate/  ← schemas + rules + runner
│   ├── eval/      ← L1–L6 (L1+L2 implemented, L3–L6 stubbed with interfaces)
│   ├── audit/     ← bias + quality + license
│   ├── orchestration/ ← manifest + checkpoints + worker (dev mode)
│   ├── models/ pipeline/ dedup/ curriculum/ tasks/
│   ├── train/ agent/ release/ observability/    ← stubs for later phases
│   └── utils/
├── notebooks/                 ← 00_setup, 01_worker_dev, 02_chaos_and_eval
├── scripts/                   ← bootstrap_drive, bootstrap_r2, run_eval, export_dataset
├── tests/
│   ├── unit/                  ← one per module
│   ├── property/              ← hypothesis: FSM, journal, dedup
│   ├── chaos/                 ← kill-during-write, two-workers-same-batch, …
│   ├── golden/                ← fixed-seed exact-match
│   └── load/ soak/            ← opt-in via -m "load" or -m "soak"
├── chaos/                     ← operational chaos scenarios (YAML)
├── observability/             ← prometheus rules + grafana dashboards
├── docs/                      ← DESIGN, OPERATIONS, LICENSES
└── audit/                     ← generated audit reports
```

## Develop locally (not in Colab)

```bash
git clone https://github.com/anomalyco/dataSyn.git
cd dataSyn
make install       # pip install -e ".[dev]"
make test          # pytest
make lint          # ruff check
make typecheck     # mypy --strict
make bandit        # bandit -r dataSyn/
make chaos         # python -m dataSyn chaos run --suite phase0
make all-checks    # everything above
```

## License

Apache-2.0. See [LICENSE](LICENSE). Note that model-specific licenses (Qwen: Apache-2.0, Phi: MIT, Gemma: custom TOU) are tracked per-record and surfaced in the generated [LICENSES.md](docs/LICENSES.md).
"# DataSyn" 
