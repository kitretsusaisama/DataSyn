"""Typed config models, flattened to match ``configs/default.yaml``.

The strict models in this module mirror the existing YAML shape exactly so
that ``load_config_typed('configs/default.yaml')`` succeeds without any
YAML migration. Field names use snake_case; nested groups in the YAML are
flattened with double-underscore-style names (e.g. ``pipeline_debate_enabled``)
*or* kept as a single typed group when the YAML already groups them.

The contract is the same as the rest of the strict models: ``extra='forbid'``,
``frozen=True``, and every field has a default so the typed view can be
constructed from an empty dict.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from dataSyn.schema import StrictModel, register_schema


@register_schema("StorageConfig2")
class StorageConfig2(StrictModel):
    backend: Literal["fake", "local", "drive", "r2"] = "fake"
    root: str = "dataSyn"
    mirror: str | None = None
    bucket: str | None = None
    drive_service_account_json: str | None = None


@register_schema("ModelsConfig2")
class ModelsConfig2(StrictModel):
    answer: list[str] = Field(default_factory=list, max_length=8)
    critic: list[str] = Field(default_factory=list, max_length=8)
    judge: list[str] = Field(default_factory=list, max_length=8)
    pool_size: int = Field(default=1, ge=1, le=16)
    max_inflight_per_model: int = Field(default=8, ge=1, le=512)
    quantize: Literal["none", "int4", "int8"] = "none"
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    endpoint: str | None = None


@register_schema("PipelineConfig2")
class PipelineConfig2(StrictModel):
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


@register_schema("ValidationConfig2")
class ValidationConfig2(StrictModel):
    min_answer_chars: int = Field(default=20, ge=1)
    max_repeat_ngram: int = Field(default=3, ge=1)
    schema_strict: bool = True
    reject_placeholders: bool = True


@register_schema("DedupConfig2")
class DedupConfig2(StrictModel):
    enabled: bool = True
    threshold: float = Field(default=0.93, ge=0.0, lt=1.0)
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cluster_cap_enabled: bool = True
    cluster_cap_min_floor: int = Field(default=100, ge=1)


@register_schema("OrchestrationConfig2")
class OrchestrationConfig2(StrictModel):
    batch_size: int = Field(default=200, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    lock_ttl_s: int = Field(default=1800, ge=1)
    stale_heartbeat_s: int = Field(default=300, ge=1)
    journal_local_path: str = ".dataSyn/journal.jsonl"
    journal_remote_prefix: str = "journals"


@register_schema("ControlConfig2")
class ControlConfig2(StrictModel):
    state: Literal["RUN", "PAUSE", "DRAIN"] = "RUN"
    poll_interval_s: int = Field(default=5, ge=1)


@register_schema("AuditConfig2")
class AuditConfig2(StrictModel):
    cadence_bias: Literal["weekly", "nightly", "on_release", "adhoc"] = "weekly"
    cadence_drift: Literal["weekly", "nightly", "on_release", "adhoc"] = "nightly"
    cadence_license: Literal["weekly", "nightly", "on_release", "adhoc"] = "on_release"
    coverage_cvm_max: float = Field(default=0.30, ge=0.0, le=1.0)
    model_entropy_min: float = Field(default=0.8, ge=0.0, le=1.0)
    refusal_rate_max: float = Field(default=0.02, ge=0.0, le=1.0)
    difficulty_kappa_min: float = Field(default=0.4, ge=0.0)


@register_schema("ReleaseConfig2")
class ReleaseConfig2(StrictModel):
    validator_pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    dup_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    judge_p50_quality: float = Field(default=4.0, ge=0.0, le=5.0)
    eval_lift_min_suites: int = Field(default=2, ge=0, le=16)
    coverage_cvm_max: float = Field(default=0.30, ge=0.0, le=1.0)
    refusal_rate_max: float = Field(default=0.02, ge=0.0, le=1.0)
    license_allowlist: list[str] = Field(default_factory=list, max_length=64)
    denied_license_flags: list[str] = Field(default_factory=list, max_length=64)
    reproducibility_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)


@register_schema("LoggingConfig2")
class LoggingConfig2(StrictModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_output: bool = True
    redact_secrets: bool = True
    redact_pii: bool = True
    line_rate_cap_per_s: int = Field(default=100, ge=1)


@register_schema("ObservabilityConfig2")
class ObservabilityConfig2(StrictModel):
    metrics_enabled: bool = True
    metrics_port: int = Field(default=9090, ge=1, le=65535)
    traces_enabled: bool = True
    trace_sample_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    trace_exporter: Literal["otlp", "console", "none"] = "otlp"
    trace_endpoint: str | None = None


@register_schema("AppConfig2")
class AppConfig2(StrictModel):
    """Strict, YAML-shape-matched view of the existing ``configs/default.yaml``."""

    storage: StorageConfig2 = Field(default_factory=StorageConfig2)
    models: ModelsConfig2 = Field(default_factory=ModelsConfig2)
    pipeline: PipelineConfig2 = Field(default_factory=PipelineConfig2)
    validation: ValidationConfig2 = Field(default_factory=ValidationConfig2)
    dedup: DedupConfig2 = Field(default_factory=DedupConfig2)
    orchestration: OrchestrationConfig2 = Field(default_factory=OrchestrationConfig2)
    control: ControlConfig2 = Field(default_factory=ControlConfig2)
    audit: AuditConfig2 = Field(default_factory=AuditConfig2)
    release: ReleaseConfig2 = Field(default_factory=ReleaseConfig2)
    logging: LoggingConfig2 = Field(default_factory=LoggingConfig2)
    observability: ObservabilityConfig2 = Field(default_factory=ObservabilityConfig2)
