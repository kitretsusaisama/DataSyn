# dataSyn — Operations Runbook

> How to run, pause, recover, audit, and release the dataSyn system.

## 1. Bootstrap

### First-time setup
```bash
git clone <repo> && cd dataSyn
pip install -e ".[dev]"
pre-commit install

# Drive (free Colab, default)
python -m dataSyn bootstrap --storage drive
# Creates: dataSyn/{records,manifest,checkpoints,dlq,audit}
# Initializes manifest at v0, control at RUN

# R2 (when scaling)
export DATASYN__R2__ACCOUNT_ID=...
export DATASYN__R2__ACCESS_KEY=...
export DATASYN__R2__SECRET_KEY=...
python -m dataSyn bootstrap --storage r2
```

### Pin dependencies
```bash
python -m dataSyn pin snapshot          # writes pin/snapshot.yaml
python -m dataSyn pin verify            # asserts current env matches snapshot
```

## 2. Daily Operations

### Run a worker
```bash
python -m dataSyn worker --config configs/default.yaml --worker-id w1
```
Worker runs the 5-step self-test, claims a batch, processes, journals, writes, and checkpoints.

### Scale to 5 workers
Run 5 Colab notebooks (or 5 supervisor processes on one Pro+ runtime) with distinct `--worker-id` values. Manifest CAS prevents collisions.

### Pause / resume / drain
```bash
python -m dataSyn control pause --reason "weekly audit"
python -m dataSyn control resume
python -m dataSyn control drain --reason "version upgrade"
```
- `PAUSE`: workers finish current record (≤30s), then idle
- `RESUME`: workers claim and proceed
- `DRAIN`: workers finish current batch, then exit cleanly

### Status
```bash
python -m dataSyn control status
# {state, workers_active, batches_pending, batches_running, samples_today, dup_rate, degraded_workers}

python -m dataSyn worker list
# [{worker_id, lease_expires, current_batch, samples_today, circuit_state}, ...]
```

## 3. Recovery

### Worker crashed mid-write
On next start, `recover()`:
1. Reads local journal
2. Compares to remote storage via `If-None-Match: *` probes
3. Re-emits missing records (idempotent — same content → same ID → no dup)
4. Reconciles manifest counts
5. Resumes from checkpoint

### Manifest divergence
```bash
python -m dataSyn manifest verify       # recomputes from journal + storage
python -m dataSyn manifest rebuild      # last-resort: rebuild from storage contents
```

### Storage backend down
- Drive outage: workers using R2 mirror continue
- R2 outage: workers using Drive continue
- Both down: workers enter `FATAL_STORAGE`, orchestrator halts new claims
- Resume when storage is back: pending batches re-emit cleanly

## 4. Chaos Drills (run weekly)

```bash
python -m dataSyn chaos run --suite weekly
```
Includes:
- `kill_during_write` — SIGKILL worker mid-`storage.put`
- `kill_during_cas` — SIGKILL worker mid-manifest-CAS
- `two_workers_same_batch` — manually assign same batch to two workers
- `network_partition_storage` — iptables-block the storage endpoint for 60s
- `clock_skew` — manipulate system clock ±5min, assert lease logic unaffected

Every chaos run produces a report; release is blocked if any fails.

## 5. Monitoring

### Metrics (Prometheus)
- `samples_total{worker, model, category}`
- `validator_fail_total{class}`
- `dup_drop_total`
- `circuit_state{name}` (0=closed, 1=half-open, 2=open)
- `manifest_cas_conflict_total`
- `dlq_total{class}`
- `worker_heartbeat_age_seconds`
- `worker_state{worker, state}` (0=idle, 1=running, 2=paused, 3=drain, 4=fatal)

### Dashboards
Grafana JSON in `observability/grafana/`:
- `throughput.json` — samples/hour/worker, p50/p95 latency
- `quality.json` — validator pass rate, judge p50, dup rate, L4 disagreement rate
- `license.json` — license mix over time; alert if Gemma-share > 0 in training export
- `chaos.json` — last 8 weekly runs, all green required
- `release.json` — current quality card, gate status

### Logs
Structured JSON via `structlog`. Secret/PII redaction filter on by default. Tail via:
```bash
python -m dataSyn logs tail --worker w1 --since 1h
python -m dataSyn logs search --error-class TRANSIENT_QUOTA --since 24h
```

## 6. Audit Cadence

| Job | Cadence | Output |
|---|---|---|
| Bias audit | weekly | `audit/bias-<date>.json` + diff vs. previous |
| Drift (length/refusal/difficulty) | nightly | `audit/drift-<date>.json` |
| License mix | on_release | `audit/license-<version>.json` |
| Quality score trends | nightly | `audit/quality-<date>.json` |
| Eval card (downstream) | on_train | `eval/card-<version>.json` |

Alert thresholds (PagerDuty or simple Slack webhook):
- `validator_pass_rate` < 0.93 over 4h window
- `dup_rate` > 0.07 over 4h window
- `refusal_rate` > 0.05 over 24h window
- `circuit_state` = open for any downstream > 10 min
- `dlq_total` increases by > 100 in 1h

## 7. Release Procedure

```bash
# 1. Freeze data: tag dataset version
python -m dataSyn dataset tag --version v1.3.0

# 2. Run release gate (runs all G1–G10 checks)
python -m dataSyn release gate --version v1.3.0
# Checks:
#   - data quality card (validator, dup, judge, coverage, refusal)
#   - eval card (lift on ≥2/3 benchmarks via paired re-run)
#   - license card (no Gemma in training export, generated LICENSES.md)
#   - chaos test report (last weekly run, all green)
#   - counterfactual replay (base vs. trained, same seed)

# 3. Render release artifact
python -m dataSyn release render --version v1.3.0 --out release/v1.3.0/
#   - merged model
#   - data quality card
#   - eval card
#   - LICENSES.md (generated)
#   - MODEL_CARD.md
#   - DATA_CARD.md (sources, proportions, audit summary)

# 4. Two-reviewer sign-off
# (manual; release/v1.3.0/SIGNATURES.md)

# 5. Publish (manual, opt-in)
# never auto-push to HF Hub
```

## 8. DLQ Management

```bash
python -m dataSyn dlq inspect --batch X
python -m dataSyn dlq replay --batch X        # re-try; idempotent
python -m dataSyn dlq quarantine --batch X    # mark batch POISONED, exclude from training
```

## 9. Secrets

- Free Colab: use `google.colab.userdata` for HF tokens, R2 keys, GH PATs
- Paid: cloud secret manager
- `.env` only for local dev; production paths reject `.env`
- `gitleaks` in CI; rotate any leaked secret within 24h

## 10. Incident Playbooks

### Symptom: `manifest_cas_conflict_total` spike
**Cause:** Two workers raced on a batch.
**Action:** Self-heals — loser reloads and picks different batch. Investigate if sustained > 10/min: check `worker_heartbeat_age_seconds` for clock skew.

### Symptom: `circuit_state{embedding_model}=open`
**Cause:** Embedding model failing (OOM, bad revision).
**Action:** Workers degrade: dedup skipped, records tagged `degraded:true`. Restore embedding model; circuit half-opens; resume dedup. Audit which records were written `degraded:true` during outage.

### Symptom: `dlq_total` increasing
**Cause:** A new model revision or prompt template is producing malformed output.
**Action:** `dlq inspect --recent 1h`; if single error class dominates, roll back the model/template; quarantine affected batches.

### Symptom: Eval card shows regression
**Cause:** Data drift or training instability.
**Action:** Do not release. Run `python -m dataSyn audit compare --baseline v1.2.0 --candidate v1.3.0`; identify regressed stratum; inspect 50 samples; adjust prompt or filter; retrain.

## 11. Capacity & Cost

- **Throughput target (steady state):** 1k–2k samples/hour/worker (T4, 3B model, 384 tokens output)
- **Cost:** $0 infra (free Colab), $0 storage (R2 free tier or Drive) up to ~50GB
- **Hard ceiling:** 5 workers sustained; 8 burst (chaos-tested)

## 12. Change Log Discipline

Every config change goes through PR with:
- Diff of expected metrics
- Single-week shadow run (parallel to prod) before full rollout
- Updated `pin/snapshot.yaml`
- Updated `LICENSES.md` if model list changed
- Tag + data version bump if dataset-affecting
