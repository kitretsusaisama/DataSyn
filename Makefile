.PHONY: help install install-dev install-all test test-unit test-property test-chaos test-golden test-all \
        lint lint-fix format typecheck bandit pip-audit secret-scan \
        selftest smoke chaos audit audit-bias clean build all-checks

PY ?= python
PIP ?= $(PY) -m pip

help:
	@echo "dataSyn — common tasks"
	@echo "  make install         Install package (core deps)"
	@echo "  make install-dev     Install package with dev deps"
	@echo "  make install-all     Install package with all optional deps"
	@echo "  make test            Run unit + property + golden + chaos"
	@echo "  make test-unit       Run unit tests only"
	@echo "  make test-property   Run property-based tests only"
	@echo "  make test-chaos      Run chaos tests only"
	@echo "  make test-golden     Run golden tests only"
	@echo "  make lint            Run ruff check"
	@echo "  make lint-fix        Run ruff check + format"
	@echo "  make format          Run ruff format"
	@echo "  make typecheck       Run mypy --strict"
	@echo "  make bandit          Run bandit"
	@echo "  make pip-audit       Run pip-audit"
	@echo "  make selftest        Run 5-step self-test on fake backend"
	@echo "  make smoke           Run smoke (50 tasks, fake backend)"
	@echo "  make chaos           Run chaos suite (phase0)"
	@echo "  make audit           Run bias audit on smoke output"
	@echo "  make all-checks      Run lint + typecheck + bandit + tests + chaos"
	@echo "  make clean           Remove caches and build artifacts"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

install-all:
	$(PIP) install -e ".[all]"

test:
	$(PY) -m pytest

test-unit:
	$(PY) -m pytest -m unit

test-property:
	$(PY) -m pytest -m property

test-chaos:
	$(PY) -m pytest -m chaos

test-golden:
	$(PY) -m pytest -m golden

test-all:
	$(PY) -m pytest -m "unit or property or chaos or golden or integration"

lint:
	$(PY) -m ruff check dataSyn tests chaos scripts

lint-fix:
	$(PY) -m ruff check --fix dataSyn tests chaos scripts
	$(PY) -m ruff format dataSyn tests chaos scripts

format:
	$(PY) -m ruff format dataSyn tests chaos scripts

typecheck:
	$(PY) -m mypy dataSyn

bandit:
	$(PY) -m bandit -r dataSyn -lll

pip-audit:
	$(PY) -m pip_audit

secret-scan:
	@command -v gitleaks >/dev/null 2>&1 && gitleaks protect --staged --no-banner || echo "gitleaks not installed; skipping"

selftest:
	$(PY) -m dataSyn selftest

smoke:
	$(PY) -m dataSyn worker --config configs/default.yaml --worker-id make-smoke --storage fake --smoke 50

chaos:
	$(PY) -m dataSyn chaos run --suite phase0

audit:
	$(PY) -m dataSyn audit bias --input audit/smoke.jsonl --report-json audit/bias-smoke.json || true

audit-bias: audit

all-checks: lint typecheck bandit test chaos

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '*.egg-info' -exec rm -rf {} + 2>/dev/null || true
