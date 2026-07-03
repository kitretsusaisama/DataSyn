"""Strict Pydantic v2 models for every storage-bound and I/O-bound object.

These are the canonical schemas for dataSyn. The existing ``dataclass``
implementations (``dataSyn.journal.JournalEntry``,
``dataSyn.orchestration.manifest.Batch``, etc.) remain as the in-process
representation; the strict models here are the wire/storage format and the
JSON Schema source of truth.

The design contract:

- Every record, manifest, journal, control, eval, train, and release object
  is a ``StrictModel``.
- The on-disk JSON for a journal entry, manifest, or control snapshot must
  round-trip through the corresponding strict model. If a code path writes
  a dict that doesn't validate, it is a bug.
- Unknown fields are rejected (``extra='forbid'``); mutation is rejected
  (``frozen=True``); whitespace is normalized; ``bytes`` round-trip safely
  through JSON.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import Field

from dataSyn.fsm import BatchState, ControlState
from dataSyn.schema import StrictModel, register_schema


# ---------------------------------------------------------------------------
# IDs and provenance
# ---------------------------------------------------------------------------


@register_schema("RecordId")
class RecordId(StrictModel):
    """Content-addressable record identifier. ``<prefix>_<hex>``.

    The prefix is one of ``dataSyn.ids.ID_PREFIXES``; the hex digest is
    blake2b-256 over the canonical record content.
    """

    prefix: Literal["cot_", "sft_", "crit_", "deb_", "tool_", "code_", "batch_", "worker_", "manifest_", "control_", "ckpt_", "release_"]
    hex_digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")

    @property
    def value(self) -> str:
        return f"{self.prefix}{self.hex_digest}"


@register_schema("Provenance")
class Provenance(StrictModel):
    """Provenance for a generated record. Stamped at generation time.

    Captures every input that contributed to the record so it can be
    reproduced: model revision, prompt template, seed, batch, manifest.
    """

    model_id: str = Field(min_length=1, max_length=128)
    model_revision: str = Field(min_length=40, max_length=64, pattern=r"^[0-9a-f]{40,64}$")
    prompt_template_id: str = Field(min_length=1, max_length=128)
    prompt_template_sha: str = Field(min_length=40, max_length=64, pattern=r"^[0-9a-f]{40,64}$")
    seed: int = Field(ge=0, le=2**31 - 1)
    batch_id: str = Field(min_length=1, max_length=128)
    manifest_revision: int = Field(ge=0)
    span_id: str | None = None


@register_schema("License")
class License(StrictModel):
    """License tag for a record. Enforced at load time by ``dataSyn.license``."""

    spdx_id: str = Field(min_length=1, max_length=64)
    flags: list[str] = Field(default_factory=list, max_length=32)
    source: str = Field(default="model", max_length=64)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@register_schema("Record")
class Record(StrictModel):
    """A single generated record. The unit of the dataset.

    ``type`` is one of the canonical record kinds: ``cot``, ``sft``,
    ``critique``, ``debate``, ``tool``, ``code``. ``category`` and
    ``domain`` are free-form strings used by the audit pipeline for bias
    coverage. ``question`` and ``answer`` are the user-visible fields; the
    other fields (``reasoning``, ``code``, etc.) are optional and only
    populated for the matching record type.
    """

    id: str = Field(min_length=8, max_length=128, pattern=r"^[a-z]+_[0-9a-f]{8,64}$")
    type: Literal["cot", "sft", "critique", "debate", "tool", "code"]
    category: str = Field(min_length=1, max_length=128)
    domain: str = Field(min_length=1, max_length=128)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    reasoning: str | None = None
    code: str | None = None
    source_models: list[str] = Field(default_factory=list, max_length=16)
    provenance: Provenance
    license: License
    created_at: str = Field(min_length=20, max_length=40)
    schema_version: int = Field(default=1, ge=1)


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------


@register_schema("JournalStatus")
class JournalStatus(StrictModel):
    """The lifecycle status of a journal entry. Mirrors the existing
    ``JournalEntry.status`` string set: ``pending``, ``written``, ``failed``."""

    value: Literal["pending", "written", "failed"]


@register_schema("JournalEntry")
class JournalEntry(StrictModel):
    """Strict schema for a journal entry. See ``dataSyn.journal.JournalEntry``.

    ``extra='forbid'`` ensures the on-disk JSON never accumulates stale
    fields; ``frozen=True`` ensures the journal's append-only contract is
    preserved end-to-end.
    """

    ts: str = Field(min_length=20, max_length=40)
    record_id: str = Field(min_length=8, max_length=128)
    batch_id: str = Field(min_length=1, max_length=128)
    attempt: int = Field(ge=1, le=2**16)
    payload_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    status: Literal["pending", "written", "failed"]
    error: str | None = None


# ---------------------------------------------------------------------------
# Manifest + control
# ---------------------------------------------------------------------------


@register_schema("Batch")
class Batch(StrictModel):
    """A single batch in the manifest. Mirrors ``dataSyn.orchestration.manifest.Batch``.

    The on-disk format is identical to the existing dict shape so the
    ``Manifest`` implementation can use ``Batch.model_validate`` as a strict
    gate.
    """

    id: str = Field(pattern=r"^batch_[0-9a-f]{8,64}$")
    state: BatchState
    owner: str = ""
    lease_expires_at: str = ""
    heartbeat_at: str = ""
    attempt: int = Field(default=0, ge=0, le=2**16)
    records_total: int = Field(default=0, ge=0)
    records_done: int = Field(default=0, ge=0)
    created_at: str = Field(min_length=20, max_length=40)
    updated_at: str = Field(min_length=20, max_length=40)
    error: str = ""


@register_schema("ManifestSnapshot")
class ManifestSnapshot(StrictModel):
    """The manifest's current snapshot. Mirrors ``ManifestSnapshot``."""

    version: int = Field(ge=0)
    batches: list[Batch] = Field(default_factory=list, max_length=10_000)


@register_schema("ControlSnapshot")
class ControlSnapshot(StrictModel):
    """The control plane's current state. Mirrors ``ControlSnapshot``."""

    state: ControlState
    version: int = Field(ge=0)
    updated_at: str = ""
    updated_by: str = ""
    reason: str = ""


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


@register_schema("StorageObject")
class StorageObject(StrictModel):
    """A read result from a storage backend. Adds metadata to the bare-bytes API.

    ``etag`` and ``version`` are the CAS primitives; ``size`` and
    ``last_modified`` are returned by all backends; ``content_type`` and
    ``metadata`` are set by ``put_with_metadata``.
    """

    key: str = Field(min_length=1, max_length=1024)
    data: bytes
    etag: str = ""
    version: int = Field(default=0, ge=0)
    size: int = Field(ge=0)
    last_modified: str = ""
    content_type: str = "application/octet-stream"
    metadata: dict[str, str] = Field(default_factory=dict, max_length=64)


# ---------------------------------------------------------------------------
# Eval layers
# ---------------------------------------------------------------------------


@register_schema("EvalResult")
class EvalResult(StrictModel):
    """Strict schema for an evaluator's result. Mirrors ``EvalResult``.

    The existing dataclass (``dataSyn.eval.layers.EvalResult``) remains;
    this strict model is the wire format and the L3/L4/L5/L6 return type.
    """

    layer: Literal["L1", "L2", "L3", "L4", "L5", "L6"]
    record_id: str = Field(min_length=8, max_length=128)
    ok: bool
    score: float | None = Field(default=None, ge=0.0, le=5.0)
    reasons: list[str] = Field(default_factory=list, max_length=64)
    extra: dict[str, Any] = Field(default_factory=dict, max_length=64)


# ---------------------------------------------------------------------------
# Models registry (strict)
# ---------------------------------------------------------------------------


@register_schema("Quantization")
class Quantization(StrictModel):
    """Quantization mode for a loaded model."""

    value: Literal["none", "int4", "int8"]


@register_schema("DType")
class DType(StrictModel):
    """Computation dtype for a loaded model."""

    value: Literal["float32", "float16", "bfloat16"]


@register_schema("ModelEntry")
class ModelEntry(StrictModel):
    """Strict schema for a model registry entry. Mirrors the dict shape in
    ``dataSyn.models.registry.REGISTRY``."""

    hf_repo: str = Field(min_length=1, max_length=256)
    revision: str = Field(default="", max_length=64)
    license: str = Field(min_length=1, max_length=64)
    role: list[Literal["answer", "critic", "judge"]] = Field(min_length=1, max_length=4)
    vram_gb: int = Field(ge=1, le=128)


@register_schema("GenerationResult")
class GenerationResult(StrictModel):
    """Result of a single ``models.inference.generate`` call."""

    text: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0, le=2**16)
    finish_reason: Literal["eos", "length", "circuit_open", "timeout", "error"]
    seed: int = Field(ge=0, le=2**31 - 1)
    revision_sha: str = Field(min_length=40, max_length=64, pattern=r"^[0-9a-f]{40,64}$")
    latency_ms: int = Field(ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


# ---------------------------------------------------------------------------
# Pipeline DAG
# ---------------------------------------------------------------------------


@register_schema("PipelineStepKind")
class PipelineStepKind(StrictModel):
    """The kind of a pipeline step. Determines which stage function runs."""

    value: Literal["answer", "critique", "debate", "verifier", "dedup", "difficulty", "audit", "custom"]


@register_schema("PipelineStep")
class PipelineStep(StrictModel):
    """A single step in the pipeline DAG."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    kind: PipelineStepKind
    model_id: str | None = None
    depends_on: list[str] = Field(default_factory=list, max_length=32)
    retry: int = Field(default=0, ge=0, le=16)
    timeout_s: int = Field(default=60, ge=1, le=3600)
    cacheable: bool = True
    when: str | None = None


@register_schema("RunBudget")
class RunBudget(StrictModel):
    """Budgets for a single pipeline / agent run. Kill-switch when any is hit."""

    max_steps: int = Field(default=64, ge=1, le=4096)
    max_tokens: int = Field(default=200_000, ge=1)
    max_cost_usd: float = Field(default=10.0, ge=0.0)
    max_wallclock_s: int = Field(default=3600, ge=1, le=86400)


@register_schema("Pipeline")
class Pipeline(StrictModel):
    """A typed pipeline DAG. The runtime walks this with topological sort."""

    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]*$")
    version: int = Field(default=1, ge=1)
    steps: list[PipelineStep] = Field(min_length=1, max_length=64)
    budget: RunBudget = Field(default_factory=RunBudget)


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------


@register_schema("Embedding")
class Embedding(StrictModel):
    """A single record's embedding. L2-normalized."""

    vector: list[float] = Field(min_length=8, max_length=8192)
    model_id: str = Field(min_length=1, max_length=128)
    dim: int = Field(ge=8, le=8192)
    l2_norm: float = Field(ge=0.0, le=10.0)


@register_schema("DedupReport")
class DedupReport(StrictModel):
    """Result of a dedup sweep."""

    sweep_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    clusters: int = Field(ge=0)
    duplicates: int = Field(ge=0)
    sweep_seconds: float = Field(ge=0.0)
    shards: list[str] = Field(default_factory=list, max_length=256)
    threshold: float = Field(ge=0.0, le=1.0)
    dropped_for_cap: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------


@register_schema("DifficultyLabel")
class DifficultyLabel(StrictModel):
    """Per-record difficulty. Used by curriculum sampling."""

    kappa: float = Field(ge=0.0, le=10.0)
    label: Literal["easy", "medium", "hard"]
    components: dict[str, float] = Field(default_factory=dict, max_length=16)


# ---------------------------------------------------------------------------
# Audit + Release
# ---------------------------------------------------------------------------


@register_schema("BiasReport")
class BiasReport(StrictModel):
    """Audit output. The bias CLI emits one of these."""

    cadence: Literal["weekly", "nightly", "on_release", "adhoc"]
    records_analyzed: int = Field(ge=0)
    coverage_cvm: float = Field(ge=0.0)
    model_entropy: float = Field(ge=0.0)
    refusal_rate: float = Field(ge=0.0, le=1.0)
    length_drift: float = Field(ge=0.0)
    difficulty_kappa: float = Field(ge=0.0)
    ok: bool
    findings: list[str] = Field(default_factory=list, max_length=64)


@register_schema("GateCheck")
class GateCheck(StrictModel):
    """A single check in the release gate."""

    name: str = Field(min_length=1, max_length=64)
    ok: bool
    observed: float
    threshold: float
    comparator: Literal[">=", "<=", "==", ">", "<"]
    detail: str = ""


@register_schema("GateBlocker")
class GateBlocker(StrictModel):
    """A release-gate blocker."""

    check: str = Field(min_length=1, max_length=64)
    severity: Literal["high", "medium", "low"]
    message: str


@register_schema("GateVerdict")
class GateVerdict(StrictModel):
    """The full release-gate verdict. A release is published iff ``ok``."""

    version: str = Field(min_length=1, max_length=32, pattern=r"^v\d+\.\d+\.\d+(-[a-z0-9.]+)?$")
    ok: bool
    checks: list[GateCheck] = Field(default_factory=list, max_length=64)
    blockers: list[GateBlocker] = Field(default_factory=list, max_length=64)
    decided_at: str = Field(min_length=20, max_length=40)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@register_schema("AgentRole")
class AgentRole(StrictModel):
    """The role of a model in the agent runtime."""

    value: Literal["planner", "verifier", "executor", "summarizer"]


@register_schema("Verdict")
class Verdict(StrictModel):
    """The verifier's per-claim verdict."""

    claim: str
    evidence: str
    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


@register_schema("MemoryTrace")
class MemoryTrace(StrictModel):
    """A single step of an agent's memory."""

    run_id: str = Field(min_length=1, max_length=64)
    step: int = Field(ge=0, le=2**20)
    role: Literal["user", "planner", "tool", "verifier", "system"]
    content: str = Field(max_length=200_000)
    tool_call: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    verifier_verdict: Verdict | None = None
    span_id: str | None = None
    ts: str = Field(min_length=20, max_length=40)


@register_schema("RunResult")
class RunResult(StrictModel):
    """The result of an agent run."""

    run_id: str = Field(min_length=1, max_length=64)
    goal: str
    final_answer: str
    steps: int = Field(ge=0)
    tokens_used: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    wallclock_s: float = Field(ge=0.0)
    finished_reason: Literal["ok", "budget", "error", "circuit_open", "timeout"]


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@register_schema("LineageNode")
class LineageNode(StrictModel):
    """A node in the provenance graph."""

    id: str = Field(min_length=1, max_length=128)
    kind: Literal["record", "batch", "manifest", "release", "model", "template", "dataset"]
    sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    created_at: str = Field(min_length=20, max_length=40)


@register_schema("LineageEdge")
class LineageEdge(StrictModel):
    """An edge in the provenance graph."""

    src: str = Field(min_length=1, max_length=128)
    dst: str = Field(min_length=1, max_length=128)
    relation: Literal["generated_by", "part_of", "released_as", "trained_on", "evaluated_by", "deduped_against"]


@register_schema("ReplayReport")
class ReplayReport(StrictModel):
    """Result of a single replay run. ``byte_identical`` is False if the
    hardware tolerance was exceeded (typical for floating-point matmul)."""

    batch_id: str = Field(min_length=1, max_length=128)
    records: int = Field(ge=0)
    divergence_rate: float = Field(ge=0.0, le=1.0)
    byte_identical: bool
    wallclock_s: float = Field(ge=0.0)
    per_record_diff: dict[str, float] = Field(default_factory=dict, max_length=10_000)


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


@register_schema("CostLedger")
class CostLedger(StrictModel):
    """Running cost ledger per model. Blocked by the release gate if
    ``cost_usd_total > budget_usd``."""

    cost_usd_total: float = Field(default=0.0, ge=0.0)
    budget_usd: float = Field(default=100.0, ge=0.0)
    per_model: dict[str, float] = Field(default_factory=dict, max_length=64)
    blocked: bool = False


# ---------------------------------------------------------------------------
# Secrets (shape, never the value)
# ---------------------------------------------------------------------------


@register_schema("SecretPresence")
class SecretPresence(StrictModel):
    """A doctor report for a single secret slot. Never the value itself."""

    name: str = Field(min_length=1, max_length=64)
    present: bool
    source: Literal["env", "yaml", "missing"]
    sha256_prefix: str = Field(default="", min_length=0, max_length=16)
    required: bool = True


@register_schema("SecretsReport")
class SecretsReport(StrictModel):
    """Output of ``dataSyn secrets doctor``."""

    secrets: list[SecretPresence] = Field(default_factory=list, max_length=64)
    ok: bool
    missing_required: list[str] = Field(default_factory=list, max_length=64)


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------


@register_schema("LoraConfigDump")
class LoraConfigDump(StrictModel):
    """Persisted PEFT LoRA config."""

    r: int = Field(ge=1, le=256)
    alpha: int = Field(ge=1, le=512)
    target_modules: list[str] = Field(min_length=1, max_length=32)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"


@register_schema("TrainConfig")
class TrainConfig(StrictModel):
    """Persisted training config. Stamped into the release artifact."""

    seed: int = Field(ge=0, le=2**31 - 1)
    data_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    base_model_sha: str = Field(min_length=40, max_length=64, pattern=r"^[0-9a-f]{40,64}$")
    tokenizer_sha: str = Field(min_length=40, max_length=64, pattern=r"^[0-9a-f]{40,64}$")
    lora: LoraConfigDump
    learning_rate: float = Field(ge=0.0, le=1.0)
    batch_size: int = Field(ge=1, le=4096)
    grad_accum: int = Field(ge=1, le=4096)
    num_train_epochs: int = Field(ge=1, le=1000)
    max_steps: int = Field(default=-1, ge=-1)
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)


@register_schema("DPOPair")
class DPOPair(StrictModel):
    """A single chosen/rejected pair for DPO."""

    record_id: str = Field(min_length=8, max_length=128)
    chosen: str
    rejected: str
    l3_score_chosen: float = Field(ge=0.0, le=5.0)
    l3_score_rejected: float = Field(ge=0.0, le=5.0)


@register_schema("MergedModel")
class MergedModel(StrictModel):
    """Output of ``dataSyn.train.merge``."""

    path: str
    format: Literal["fp16", "bf16", "gguf", "int4"]
    sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(ge=0)


@register_schema("TrainCard")
class TrainCard(StrictModel):
    """Output of ``dataSyn.train.eval``."""

    version: str = Field(pattern=r"^v\d+\.\d+\.\d+(-[a-z0-9.]+)?$")
    config: TrainConfig
    adapter_sha: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    per_benchmark: dict[str, float] = Field(default_factory=dict, max_length=32)
    lift_vs_base: dict[str, float] = Field(default_factory=dict, max_length=32)
    ok_to_release: bool
    decided_at: str = Field(min_length=20, max_length=40)


# ---------------------------------------------------------------------------
# License policy
# ---------------------------------------------------------------------------


@register_schema("LicensePolicy")
class LicensePolicy(StrictModel):
    """The license allowlist / denylist enforced at load time."""

    allowlist: list[str] = Field(default_factory=list, max_length=64)
    denied_flags: list[str] = Field(default_factory=list, max_length=64)
    per_dataset_overrides: dict[str, list[str]] = Field(default_factory=dict, max_length=64)


# ---------------------------------------------------------------------------
# Config (typed views of the existing YAML)
# ---------------------------------------------------------------------------


@register_schema("StorageConfig")
class StorageConfig(StrictModel):
    backend: Literal["fake", "local", "drive", "r2"] = "fake"
    root: str = "dataSyn"
    mirror: str | None = None
    bucket: str | None = None
    drive_service_account_json: str | None = None


@register_schema("ModelsConfig")
class ModelsConfig(StrictModel):
    answer: list[str] = Field(default_factory=list, max_length=8)
    critic: list[str] = Field(default_factory=list, max_length=8)
    judge: list[str] = Field(default_factory=list, max_length=8)
    pool_size: int = Field(default=1, ge=1, le=16)
    max_inflight_per_model: int = Field(default=8, ge=1, le=512)
    quantize: Literal["none", "int4", "int8"] = "none"
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    endpoint: str | None = None


@register_schema("PipelineConfig")
class PipelineConfig(StrictModel):
    steps: list[Literal["answer", "critique", "verifier"]] = Field(
        default_factory=lambda: ["answer", "critique", "verifier"],
        max_length=8,
    )
    debate_enabled: bool = False
    debate_max_rounds: int = Field(default=2, ge=0, le=16)
    max_new_tokens: int = Field(default=384, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


@register_schema("ValidationConfig")
class ValidationConfig(StrictModel):
    min_answer_chars: int = Field(default=20, ge=1)
    max_repeat_ngram: int = Field(default=3, ge=1)
    schema_strict: bool = True
    reject_placeholders: bool = True


@register_schema("DedupConfig")
class DedupConfig(StrictModel):
    enabled: bool = True
    threshold: float = Field(default=0.93, ge=0.0, lt=1.0)
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cluster_cap_enabled: bool = True
    cluster_cap_min_floor: int = Field(default=100, ge=1)


@register_schema("OrchestrationConfig")
class OrchestrationConfig(StrictModel):
    batch_size: int = Field(default=200, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    lock_ttl_s: int = Field(default=1800, ge=1)
    stale_heartbeat_s: int = Field(default=300, ge=1)
    journal_local_path: str = ".dataSyn/journal.jsonl"
    journal_remote_prefix: str = "journals"


@register_schema("ControlConfig")
class ControlConfig(StrictModel):
    state: Literal["RUN", "PAUSE", "DRAIN"] = "RUN"
    poll_interval_s: int = Field(default=5, ge=1)


@register_schema("AuditConfig")
class AuditConfig(StrictModel):
    bias_cadence: Literal["weekly", "nightly", "on_release", "adhoc"] = "weekly"
    drift_cadence: Literal["weekly", "nightly", "on_release", "adhoc"] = "nightly"
    license_cadence: Literal["weekly", "nightly", "on_release", "adhoc"] = "on_release"
    coverage_cvm_max: float = Field(default=0.30, ge=0.0, le=1.0)
    model_entropy_min: float = Field(default=0.8, ge=0.0, le=1.0)
    refusal_rate_max: float = Field(default=0.02, ge=0.0, le=1.0)
    difficulty_kappa_min: float = Field(default=0.4, ge=0.0)


@register_schema("ReleaseConfig")
class ReleaseConfig(StrictModel):
    validator_pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    dup_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    judge_p50_quality: float = Field(default=4.0, ge=0.0, le=5.0)
    eval_lift_min_suites: int = Field(default=2, ge=0, le=16)
    coverage_cvm_max: float = Field(default=0.30, ge=0.0, le=1.0)
    refusal_rate_max: float = Field(default=0.02, ge=0.0, le=1.0)
    license_allowlist: list[str] = Field(default_factory=list, max_length=64)
    denied_license_flags: list[str] = Field(default_factory=list, max_length=64)
    reproducibility_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)


@register_schema("LoggingConfig")
class LoggingConfig(StrictModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_output: bool = True
    redact_secrets: bool = True
    redact_pii: bool = True
    line_rate_cap_per_s: int = Field(default=100, ge=1)


@register_schema("ObservabilityConfig")
class ObservabilityConfig(StrictModel):
    metrics_enabled: bool = True
    metrics_port: int = Field(default=9090, ge=1, le=65535)
    traces_enabled: bool = True
    trace_sample_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    trace_exporter: Literal["otlp", "console", "none"] = "otlp"
    trace_endpoint: str | None = None


@register_schema("AgentConfig")
class AgentConfig(StrictModel):
    planner_model_id: str = "qwen2.5-3b-instruct"
    verifier_model_id: str = "phi-3.5-mini-instruct"
    planner_endpoint: str | None = None
    verifier_endpoint: str | None = None
    max_steps: int = Field(default=32, ge=1, le=4096)
    sandbox_dir: str = ".dataSyn/sandbox"
    api_bearer_token_secret: str = "api.bearer_token"


@register_schema("ToolsConfig")
class ToolsConfig(StrictModel):
    python_use_pyodide: bool = True
    http_allowlist_hosts: list[str] = Field(default_factory=list, max_length=128)
    github_allowed_ops: list[str] = Field(
        default_factory=lambda: ["issues.read", "pr.read", "pr.create", "search.code"],
        max_length=32,
    )
    search_provider: Literal["serper", "bing", "ddg", "none"] = "none"


@register_schema("AppConfig")
class AppConfig(StrictModel):
    """The top-level typed config view. The existing YAML loader populates this."""

    storage: StorageConfig = Field(default_factory=StorageConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    control: ControlConfig = Field(default_factory=ControlConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)
    release: ReleaseConfig = Field(default_factory=ReleaseConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

