# dataSyn — Design Document

> End-to-end Colab-orchestrated synthetic dataset factory + QLoRA training + agent runtime.
> Status: v1.0 design. Source of truth supersedes earlier research notes in `deep-research-report*.md`.

## 1. Scope

- Generation (multi-model: Qwen, Phi, Gemma) + validation + dedup + curriculum
- Training (QLoRA SFT, then DPO) of Qwen2.5-3B-Instruct (primary) / Phi-3.5-mini-instruct (fallback)
- Agent: planner + memory + verifier + tools (shell, python, http, github, files, search)
- 1M validated, deduplicated samples, gated release with full quality card

## 2. Non-Negotiable Guarantees

| # | Property | Enforcement |
|---|---|---|
| G1 | No duplicate records ever | Content-addressable IDs (blake3) + storage `If-None-Match: *` |
| G2 | No silent data loss | Write-ahead journal + checkpoint-before-ack |
| G3 | All metrics reproducible from raw logs | Logs are source of truth; aggregates derived only |
| G4 | Every record traceable to model rev + prompt template + seed | Provenance stamped at generation |
| G5 | License flags on every record; training cannot include disallowed rows | Allowlist at load, CI-gated |
| G6 | Pause stops new work within one record; resume leaves no gap or overlap | Control plane + CAS + journal replay |
| G7 | Bias audited weekly | Coverage, model entropy, length drift, refusal rate, difficulty κ |
| G8 | Trained model evaluated on fixed held-out before release | Eval gate |
| G9 | Same seed → byte-identical generations (±hardware tolerance) | Pinned seeds + revisions + stored generation config |
| G10 | No silent error swallowing | Typed exceptions + DLQ + circuit-breaker metrics |

## 3. Architecture

```
[Workers] ── journal+checkpoint ──▶ [Object Store: Drive → R2]
       │                                    │
       │            ┌───────────────────────┘
       ▼            ▼
  [Manifest FSM (CAS)]  [Dedup index (FAISS, sharded)]
       │
       ▼
  [Control plane: RUN/PAUSE/DRAIN]
       │
       ▼
  [Trainer] → [Eval] → [Release gate] → [Agent runtime]
```

Components are services with explicit contracts but ship in a single Python package for free-Colab compatibility. The manifest + control plane live in the same object store as a single versioned object (no Redis, no Postgres). CAS via object-store ETag/version.

## 4. Repo Layout

```
dataSyn/
  README.md
  pyproject.toml
  Makefile
  configs/                default.yaml, control.yaml, pin.yaml, quotas.yaml, release.yaml, models/*.yaml
  dataSyn/
    ids.py                blake3 content-addressable IDs
    journal.py            write-ahead journal (local + remote)
    fsm.py                manifest state machine
    cas.py                optimistic concurrency on storage
    control_plane.py      pause/resume/drain
    circuit.py            circuit breaker
    bulkhead.py           bounded async pools
    errors.py             error taxonomy
    selftest.py           5-step startup self-test
    tasks/                generator, templates, batches
    models/               registry, loader, inference
    pipeline/             answer, critique, debate, verifier, orchestrator
    validate/             schemas, rules, run
    dedup/                embed, faiss_index, run
    curriculum/           difficulty, metadata
    storage/              base, drive, r2, factory, fake
    orchestration/        manifest, locks, checkpoints, worker, supervisor
    train/                sft, dpo, merge, eval
    agent/                planner, memory, verifier, runtime, api, tools/*
    eval/                 layers (L1–L6), judge, cross_model, downstream, card
    audit/                bias, quality, license
    release/              gate, card renderer
    observability/        metrics, traces
    utils/                hashing, retry, time, redaction
  notebooks/              00_setup, 01_worker_dev, …, 06_agent_smoke
  scripts/                bootstrap_*, run_eval, export_dataset
  tests/
    unit/                 per module
    property/             hypothesis: dedup order-invariance, FSM, journal replay
    golden/               fixed-seed exact-match fixtures
    chaos/                kill-during-write, two-workers-same-batch, network-partition
    load/                 N workers, M records
    soak/                 12h stability
  docs/                   DESIGN.md, OPERATIONS.md, LICENSES.md
  audit/                  generated reports
  chaos/                  scenarios
  observability/          prometheus rules, grafana dashboards
  release/                pipeline scripts
```

## 5. Canonical Dataset Schemas

```json
// reasoning / CoT
{"id":"cot_<blake3>","type":"cot","category":"…","domain":"…","difficulty":"easy|medium|hard",
 "question":"…","reasoning":"…","answer":"…","source_models":["qwen2.5-3b@sha256:…"],
 "prompt_template_id":"…","prompt_seed":42,"language":"en",
 "length_bucket":"short|med|long","license_flags":["apache-2.0"],
 "degraded":false,"judge_score":4.2,"created_at":"ISO-8601","generator_version":"1.3.0"}

// SFT
{"id":"sft_<blake3>","type":"sft","instruction":"…","input":"…","output":"…",…}

// self-critique
{"id":"crit_<blake3>","type":"critique","question":"…","answer":"…","critique":"…","improved_answer":"…",…}

// debate (with DPO preference)
{"id":"deb_<blake3>","type":"debate","question":"…","agent_a":"…","agent_b":"…",
 "judge_decision":"…","winner":"A|B","preference":{"chosen":"agent_b","rejected":"agent_a"},…}

// tool-use
{"id":"tool_<blake3>","type":"tool","task":"…","tool_calls":[{"tool":"http","args":{…}}],
 "tool_outputs":["…"],"final_answer":"…",…}

// code
{"id":"code_<blake3>","type":"code","problem":"…","context":"…","solution":"…",
 "tests":["…"],"language":"python",…}
```

`id` is `blake3(category || domain || canonical_prompt || model_revision || prompt_template_id || prompt_seed || nonce)`. Same inputs → same ID → second write is rejected at storage.

## 6. Pipeline

```
task → answer (all available models) → critique (cross-model)
     → [debate (optional, behind flag)] → verifier (LLM judge + heuristics)
     → L1 schema/length/repetition → L2 embedding dedup (cluster-cap)
     → L3 judge quality score → L4 cross-model consistency (sample)
     → license tag → content-addressable write → journal mark → manifest +1
```

Sample rates: L3 on 30% at write, 100% nightly; L4 on 20% at write, 100% nightly.

## 7. Concurrency & Control

- **Manifest FSM** (CAS-protected, versioned object):
  `PENDING → CLAIMED(worker, lease_expires, version) → RUNNING(heartbeat) → DONE | FAILED | POISONED`
- **No file-flag locks.** CAS on manifest is the only claim primitive.
- **Reclaim sweep** (leaderless, lease-based): any worker may flip stale `CLAIMED/RUNNING → PENDING`.
- **Control plane** states: `RUN | PAUSE | DRAIN`. Workers check at safe points (between records, between batches). `PAUSE` is bounded by one record.
- **Resume** is provably equivalent to clean run: journal replay + manifest reconciliation on startup.

## 8. Error Taxonomy & Defenses

| Class | Examples | Handler |
|---|---|---|
| TRANSIENT_NET | HTTP timeout, DNS | Retry + exponential backoff + circuit breaker |
| TRANSIENT_QUOTA | 429, 5xx, OOM-after-shrink | Backoff + circuit-break + per-model degrade |
| PERMANENT_SCHEMA | bad JSON, missing fields | Drop + DLQ + log |
| PERMANENT_LICENSE | model TOU flag mismatch | Drop + alert |
| PERMANENT_MODEL | model fails self-test | Mark `UNAVAILABLE`, exclude from rotation |
| POISONED | repeated class failures | Quarantine batch, manual review |

Circuit breakers per downstream (`huggingface`, `drive`, `r2`, `embedding_model`, `llm_judge`). Bulkheads: separate pools for `generate`, `judge`, `io`, `embed`. No `except: pass` anywhere.

## 9. Bias & Audit

Per-record provenance → nightly audit produces:
- Coverage CVM (target < 0.3) across `category × domain × difficulty × language`
- Model-mix entropy (target > 0.8 × max)
- Length distribution per category (flag if any p90 > 2× median)
- Refusal rate (target < 2%, alert > 5%)
- Template-loop detection (n-gram overlap)
- Difficulty calibration κ between heuristic and LLM judge (target > 0.4)
- Quality-by-stratum (validator pass rate per category × model)

Diversity-aware dedup: cluster cap, K tuned so removal never drops a cell below its floor count.

CLI:
```
python -m dataSyn audit bias --since 7d --report-json audit/bias-2026-06-12.json
python -m dataSyn audit compare --baseline v1.2.0 --candidate v1.3.0
```

## 10. Always-Evaluate (6 layers)

| Layer | When | What | Fail policy |
|---|---|---|---|
| L1 Syntactic | write | schema, length, repetition, placeholders | reject, retry, mark failed |
| L2 Dedup | write | cosine ≤ 0.93 (cluster-cap respects coverage floors) | reject, dup_drop |
| L3 Judge | write (30%) + nightly (100%) | quality 1-5, factuality, instruction-following | flag if <3, retry once |
| L4 Cross-model | write (20%) + nightly (100%) | ≥2 of 3 models agree on factual claims | tag `contested`, down-weight |
| L5 Downstream | every train run | base vs. trained on {GSM8K, MATH, HumanEval, DevOps held-out 200} | regression > 2pp blocks release |
| L6 Bias/drift | nightly + weekly | see §9 | SLO breach → quarantine new data |

All eval results persisted per dataset version. Release requires green "data quality card":
```json
{"dataset_version":"v1.3.0-abc1234","record_count":1_000_123,
 "license_mix":{"apache-2.0":0.71,"mit":0.18,"qwen-pp":0.08,"gemma-tou-excluded":0.03},
 "validator_pass_rate":0.962,"dup_rate":0.041,"judge_p50_quality":4.1,
 "coverage_cvm":0.21,"trained_model_eval":{"gsm8k":0.58,"math":0.21,
   "humaneval":0.34,"devops_heldout":0.62},"release_blocked":false}
```

## 11. Training

- Base: **Qwen2.5-3B-Instruct** (Apache-2.0, 32k ctx, strongest small reasoning).
- Fallback: **Phi-3.5-mini-instruct** (MIT, smaller ctx).
- Gemma excluded from training base (TOU); used only in factory generation/critique.
- SFT: TRL `SFTTrainer` + PEFT LoRA + bitsandbytes 4-bit, packing, grad checkpointing, seq 2048.
- DPO: TRL `DPOTrainer` on debate pairs.
- Eval: EleutherAI `lm-evaluation-harness` + custom JSONL harness for DevOps.
- Counterfactual eval: base + trained re-run on same held-out with seed-lock; reported lifts are real replications.

## 12. Agent

- **Tools (all, default-deny):**
  - `shell` — allow-listed commands, no network, 30s timeout, 1MB cap
  - `python` — per-call subprocess kernel, no network, 30s timeout, 1MB cap
  - `http` — domain allow-list, GET-default, 10s timeout
  - `github` — read-only via PAT
  - `files` — per-session workspace dir
  - `search` — allow-listed search HTTP API
- **Loop:** planner → step → tool call → verifier → bounded depth.
- **Memory:** short-term (in-proc dict per session) + long-term episodic (sqlite, swappable).
- **API:** FastAPI, `/chat`, `/plan`, `/run`, `/tools`, bearer auth, per-session rate limit.
- **Hardening:** sandbox-escape checklist, cross-session memory isolation tests, default-deny verified.

## 13. Configuration

```yaml
# configs/default.yaml
storage: { backend: drive, root: dataSyn, mirror: r2 }
models:
  answer: [qwen2.5-3b-instruct, phi-3.5-mini-instruct, gemma-2-2b-it]
  critic: [phi-3.5-mini-instruct]
  judge:  [qwen2.5-3b-instruct]
pipeline:
  steps: [answer, critique, verifier]
  debate: { enabled: false, max_rounds: 2 }
  max_new_tokens: 384
  temperature: 0.7
validation:
  min_answer_chars: 20
  max_repeat_ngram: 3
  schema_strict: true
dedup:
  enabled: true
  threshold: 0.93
  model: sentence-transformers/all-MiniLM-L6-v2
  cluster_cap: { min_floor: 100 }
orchestration:
  batch_size: 100
  checkpoint_every: 50
  lock_ttl_s: 1800
  stale_heartbeat_s: 300
control:
  state: RUN
audit:
  cadence: { bias: weekly, drift: nightly, license: on_release }
release:
  thresholds:
    validator_pass_rate: 0.95
    dup_rate: 0.05
    judge_p50_quality: 4.0
    eval_lift_min_suites: 2
    coverage_cvm_max: 0.30
    refusal_rate_max: 0.02
```

All values overridable via env (`DATASYN__PIPELINE__TEMPERATURE=0.9`).

## 14. License Policy

- Qwen 2.5-3B-Instruct: Apache-2.0
- Phi-3.5-mini-instruct: MIT
- Gemma-2-2B-it: custom TOU, **excluded from training of any release-eligible model**
- Every record carries `license_flags`; default allowlist = `[apache-2.0, mit, qwen-pp, public-domain]`
- `LICENSES.md` is a **generated** artifact, refreshed on every release; CI asserts it is up to date.

## 15. Roadmap

| Phase | Weeks | Exit gate |
|---|---|---|
| 0+ Foundations+ | 1 | All G1–G10 enforced via tests on fake backend; chaos suite green |
| 1 Single-worker MVP+ | 2–3 | 10k samples, golden exact-match, pause within 30s, kill-during-write → no dup |
| 2 Multi-model + multi-worker | 4–6 | 100k, two-workers-same-batch → no dup, CAS conflicts > 0 |
| 3 Dedup + curriculum + R2 | 7–9 | 300k, CVM < 0.3, refusal < 5%, κ > 0.4, R2 cutover |
| 4 Training v1 | 10–13 | ≥2/3 lift, license card signed, model card generated |
| 5 Agent full toolset | 14–18 | sandbox-escape green, memory isolation tested, default-deny verified |
| 6 1M + hardening | 19–26 | 1M, load test (8 workers, 100k) zero dup/loss, soak 12h clean, release artifact with full quality card |

Resource plan: 3-5 sustained workers on free Colab → ~1M in 6 months; aggressive thresholds apply at every phase gate.
