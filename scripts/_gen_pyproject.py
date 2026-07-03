"""Generate pyproject.toml for dataSyn v0.2.0.

This script is checked in under scripts/_gen_pyproject.py. It produces
the canonical pyproject.toml. Re-run it after editing the sections
below. The output is the single source of truth for project metadata,
deps, optional extras, coverage, ruff, mypy, pytest, bandit, radon,
vulture, and import-linter.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "pyproject.toml"

CONTENT = r"""[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "dataSyn"
version = "0.2.0"
description = "Production-grade synthetic dataset factory: GPU workers, dedup, training, agent, release."
readme = "README.md"
requires-python = ">=3.10"
license = {text = "Apache-2.0"}
authors = [{name = "dataSyn authors"}]
keywords = ["synthetic-data", "training", "lora", "agent", "dedup", "release"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: Apache Software License",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
dependencies = [
    "pydantic>=2.7,<3",
    "PyYAML>=6.0",
    "structlog>=24.1",
    "tenacity>=9.0",
    "click>=8.1",
]

[project.optional-dependencies]
models = [
    "torch>=2.2",
    "transformers>=4.42",
    "accelerate>=0.33",
    "bitsandbytes>=0.43",
]
train = [
    "peft>=0.11",
    "trl>=0.10",
    "datasets>=2.20",
    "safetensors>=0.4",
    "lm-eval==0.4.5",
]
agent = [
    "fastapi>=0.110",
    "uvicorn[standard]>=0.30",
    "httpx>=0.27",
    "urllib3>=2.2",
    "pyodide>=0.26",
]
storage = [
    "boto3>=1.34",
    "google-api-python-client>=2.130",
    "google-auth>=2.30",
    "google-auth-oauthlib>=1.2",
]
dedup = [
    "sentence-transformers>=3.0",
    "faiss-cpu>=1.8",
]
observability = [
    "prometheus-client>=0.20",
    "opentelemetry-api>=1.27",
    "opentelemetry-sdk>=1.27",
    "opentelemetry-exporter-otlp>=1.27",
]
lineage = [
    "pyarrow>=16.0",
    "duckdb>=0.10",
]
export = ["llama-cpp-python>=0.2"]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
    "hypothesis>=6.100",
    "mypy>=1.10",
    "ruff>=0.6",
    "vulture>=2.11",
    "radon>=6.0",
    "pip-audit>=2.7",
    "bandit>=1.7",
    "import-linter>=2.0",
    "mutmut>=2.4",
    "types-PyYAML",
]
all = [
    "dataSyn[models,train,agent,storage,dedup,observability,lineage,export,dev]",
]

[project.scripts]
datasyn = "dataSyn.cli:main"
dataSyn = "dataSyn.cli:main"

[project.urls]
Homepage = "https://github.com/anomalyco/dataSyn"
Issues = "https://github.com/anomalyco/dataSyn/issues"

[tool.setuptools]
include-package-data = true

[tool.setuptools.packages.find]
where = ["."]
include = ["dataSyn*"]
exclude = ["tests*", "chaos*", "docs*", "scripts*", "notebooks*", "observability*"]
namespaces = false

[tool.setuptools.package-data]
dataSyn = ["schemas/*.schema.json", "py.typed"]

# -----------------------------------------------------------------------
# Coverage - dual tier (core 90%, non-core 60%). See scripts/check_coverage.py.
# -----------------------------------------------------------------------
[tool.coverage.run]
branch = true
source = ["dataSyn"]
omit = [
    "dataSyn/schemas/*",
    "dataSyn/__main__.py",
]

[tool.coverage.report]
fail_under = 60
show_missing = true
skip_covered = false
exclude_lines = [
    "pragma: no cover",
    "raise NotImplementedError",
    "if __name__ == .__main__.:",
    "if TYPE_CHECKING:",
]

core = [
    "dataSyn/ids.py",
    "dataSyn/journal.py",
    "dataSyn/fsm.py",
    "dataSyn/cas.py",
    "dataSyn/control_plane.py",
    "dataSyn/errors.py",
    "dataSyn/circuit.py",
    "dataSyn/bulkhead.py",
    "dataSyn/storage/base.py",
    "dataSyn/storage/fake.py",
    "dataSyn/storage/local.py",
    "dataSyn/storage/drive.py",
    "dataSyn/storage/r2.py",
    "dataSyn/storage/factory.py",
    "dataSyn/validate/run.py",
    "dataSyn/validate/rules.py",
    "dataSyn/eval/layers.py",
    "dataSyn/audit/bias.py",
    "dataSyn/audit/license.py",
    "dataSyn/audit/quality.py",
    "dataSyn/observability/metrics.py",
    "dataSyn/observability/traces.py",
    "dataSyn/secrets.py",
    "dataSyn/schema/base.py",
    "dataSyn/schema/registry.py",
    "dataSyn/schema/codegen.py",
]
noncore = [
    "dataSyn/orchestration/*",
    "dataSyn/pipeline/*",
    "dataSyn/train/*",
    "dataSyn/agent/*",
    "dataSyn/dedup/*",
    "dataSyn/curriculum/*",
    "dataSyn/models/*",
    "dataSyn/release/*",
    "dataSyn/replay/*",
    "dataSyn/provenance/*",
    "dataSyn/license/*",
    "dataSyn/utils/*",
    "dataSyn/cli.py",
    "dataSyn/config.py",
    "dataSyn/config_models.py",
    "dataSyn/models_schemas.py",
    "dataSyn/selftest.py",
    "dataSyn/logging.py",
]
fail_under_core = 90
fail_under_noncore = 60

[tool.pytest.ini_options]
minversion = "8.0"
testpaths = ["tests"]
addopts = [
    "-ra",
    "--strict-markers",
    "--strict-config",
    "--tb=short",
    "-p no:cacheprovider",
]
markers = [
    "unit: Unit tests for core invariants",
    "property: Property-based tests (hypothesis)",
    "golden: Golden-output regression tests",
    "chaos: Chaos engineering tests (in-process)",
    "chaos_real: Chaos against real Drive / R2 backends; gated by DATASYN_REAL_STORAGE=1",
    "agent: Agent runtime and sandbox tests",
    "schemas: JSON schema round-trip and forbid tests",
    "observability: Metric, span, redaction tests",
    "storage: Storage backend contract tests",
    "load: Load tests (nightly only)",
    "soak: Long-running soak tests (manual, opt-in)",
    "slow: Tests that take > 5s",
]
filterwarnings = [
    "error",
    "ignore::DeprecationWarning:botocore.*",
    "ignore::DeprecationWarning:google.*",
    "ignore::PendingDeprecationWarning",
]

[tool.ruff]
line-length = 110
target-version = "py310"
extend-exclude = [".dataSyn", ".hypothesis", "dataSyn/schemas/"]

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B", "S", "UP", "SIM", "RUF", "PT", "TCH", "ANN", "PIE", "PL"]
ignore = [
    "E501",
    "B008",
    "S101",
    "PLR0913",
    "PLR2004",
    "ANN101",
    "ANN102",
    "PT011",
]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S", "ANN", "PL", "B011"]
"scripts/**" = ["S", "T201"]
"dataSyn/schemas/*" = ["ALL"]

[tool.ruff.lint.isort]
known-first-party = ["dataSyn"]
combine-as-imports = true

[tool.ruff.format]
quote-style = "double"
indent-style = "space"
docstring-code-format = true

[tool.mypy]
python_version = "3.10"
strict = false
disallow_untyped_defs = true
warn_unused_ignores = true
warn_redundant_casts = true
warn_return_any = true
no_implicit_optional = true
check_untyped_defs = true
ignore_missing_imports = true
plugins = ["pydantic.mypy"]
exclude = [
    "dataSyn/schemas/",
    ".dataSyn/",
    "scripts/",
    "tests/",
    "notebooks/",
]

[[tool.mypy.overrides]]
module = [
    "dataSyn.ids",
    "dataSyn.journal",
    "dataSyn.fsm",
    "dataSyn.cas",
    "dataSyn.control_plane",
    "dataSyn.errors",
    "dataSyn.circuit",
    "dataSyn.bulkhead",
    "dataSyn.storage",
    "dataSyn.validate",
    "dataSyn.audit",
    "dataSyn.secrets",
    "dataSyn.schema",
    "dataSyn.observability.metrics",
    "dataSyn.observability.traces",
]
strict = true
disallow_any_explicit = true

[tool.bandit]
exclude_dirs = ["tests", "dataSyn/schemas", "scripts"]
skips = ["B101"]

[tool.radon]
exclude = ["dataSyn/schemas", "tests"]

[tool.vulture]
min_confidence = 80
exclude = ["dataSyn/schemas", "tests"]

[[tool.import_linter.contract]]
name = "Core has no agent/train/dedup/release deps"
type = "forbidden"
source_modules = [
    "dataSyn.ids",
    "dataSyn.journal",
    "dataSyn.fsm",
    "dataSyn.cas",
    "dataSyn.control_plane",
    "dataSyn.errors",
    "dataSyn.circuit",
    "dataSyn.bulkhead",
    "dataSyn.storage",
    "dataSyn.validate",
    "dataSyn.audit",
    "dataSyn.secrets",
    "dataSyn.schema",
]
forbidden_modules = [
    "dataSyn.agent",
    "dataSyn.train",
    "dataSyn.dedup",
    "dataSyn.release",
    "dataSyn.models",
    "dataSyn.pipeline",
    "dataSyn.orchestration",
]

[[tool.import_linter.contract]]
name = "Storage protocol is dependency-free"
type = "forbidden"
source_modules = ["dataSyn.storage.base"]
forbidden_modules = [
    "dataSyn",
    "dataSyn.agent",
    "dataSyn.train",
    "dataSyn.models",
    "dataSyn.pipeline",
]
"""


def main() -> int:
    OUT.write_text(CONTENT, encoding="utf-8")
    print(f"wrote {OUT} ({len(CONTENT)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
