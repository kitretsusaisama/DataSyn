# dataSyn Operations Runbook

> Maps every alert to a symptom, triage step, remediation, and owner.

## Alerts

### circuit_open
- **Symptom:** `datasyn_circuit_state{name=...} == 1` for > 2 minutes.
- **Triage:** `dataSyn status` -> check which circuit is open. Look at
  recent `chaos` scenario failures; an open circuit usually means a
  downstream dependency (Drive, R2, an HF endpoint) is returning 5xx.
- **Remediation:** Wait for the circuit to half-open. If it stays open,
  switch to the local backend (`--storage local`) and re-queue the
  affected batches.
- **Owner:** on-call engineer.

### journal_divergence
- **Symptom:** `datasyn_journal_convergence_total{result="diverged"} > 0`
  during a replay.
- **Triage:** `dataSyn replay --batch-id <id>`. Compare the per-record
  diff to the original.
- **Remediation:** If divergence is consistent across re-runs, the
  journal is the source of truth: re-issue the affected batch from
  the journal replay path.
- **Owner:** on-call engineer.

### poisoned_batch
- **Symptom:** A batch entered the `POISONED` state.
- **Triage:** `dataSyn status` -> look at the batch error.
- **Remediation:** Inspect the batch's journal; if the failure is
  transient (network, quota), re-queue with `dataSyn manifest
  add-batches N`. If the failure is permanent (license, model
  unavailable), mark for review.
- **Owner:** on-call engineer.

### eval_regression
- **Symptom:** Held-out eval lift drops below `eval_lift_min_suites`
  on the next training run.
- **Triage:** Compare the new `train_card.json` to the previous one.
  Look for changes in the data SHA, the base model SHA, or the LoRA
  config.
- **Remediation:** If the change is a data issue, fix the dataset and
  re-run. If the change is a config issue, roll back to the last good
  config and re-run.
- **Owner:** ML engineer.

### cost_overrun
- **Symptom:** `datasyn_cost_usd_total` exceeds `ReleaseConfig.budget_usd`.
- **Triage:** `dataSyn status` -> check the cost gauge. Look at the
  per-model breakdown.
- **Remediation:** Stop the worker, lower `ModelsConfig.quantize` to
  `int4`, restart. If the cost is from a runaway batch, mark it
  `POISONED` and re-queue with a lower max_new_tokens.
- **Owner:** on-call engineer + ML engineer.

### dedup_cluster_blowup
- **Symptom:** A single dedup cluster grows to > 10% of the dataset.
- **Triage:** `dataSyn data inspect <cluster_id>` (or any record id
  in the cluster).
- **Remediation:** Re-run the cluster-cap sweep with a lower
  `cluster_cap_min_floor`; the existing records with the highest L3
  scores survive.
- **Owner:** ML engineer.

### gc_pause
- **Symptom:** `datasyn_gc_pause_seconds_bucket` shows > 2s pauses.
- **Triage:** Profile the worker; check VRAM usage (`nvidia-smi` if
  available).
- **Remediation:** Lower the batch size, enable gradient checkpointing,
  or quantize the model to int4.
- **Owner:** ML engineer.

### otel_export_failure
- **Symptom:** OTel exporter is failing to send spans to the collector.
- **Triage:** Check the collector endpoint (`ObservabilityConfig.trace_endpoint`).
- **Remediation:** Switch `trace_exporter` to `console` for local
  debugging; restart the worker; restore the OTLP exporter once the
  collector is reachable.
- **Owner:** on-call engineer.

## Release

- **Pre-release:** `make all-checks` (PR subset) and `make nightly`
  (full set) must be green.
- **Release:** `dataSyn release --version vX.Y.Z --config configs/default.yaml`.
- **Smoke:** `dataSyn worker --smoke 50 --storage fake` after the
  release to confirm the on-disk image works.

## Contacts

- **Code:** anomalyco/datasyn repo
- **Slack:** #datasyn-ops
