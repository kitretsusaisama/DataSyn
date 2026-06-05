"""
Colab setup notebook — exported as a regular .py with %% cell markers so it
can be run as a script too. The actual .ipynb sibling file is generated.

Quickstart:

    !git clone https://github.com/anomalyco/dataSyn.git
    %cd dataSyn
    !pip install -e ".[dev,notebook]"

    from dataSyn.storage.fake import FakeStorage
    from dataSyn.orchestration.worker import run_smoke

    storage = FakeStorage()
    result = run_smoke(storage, worker_id="colab-dev", n_records=200)
    print(result.to_dict())
"""

# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # 00 — Setup
#
# 1. Clone the repo
# 2. Install in editable mode
# 3. Run the self-test
# 4. Run a small smoke generation
#
# Designed to run on Google Colab (T4 free tier is enough for Phase 0+).

# %%
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/anomalyco/dataSyn.git"
ROOT = Path("/content/dataSyn") if Path("/content").exists() else Path.cwd() / "dataSyn"


def sh(cmd: str) -> None:
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


if not ROOT.exists():
    sh(f"git clone {REPO} {ROOT}")
else:
    print(f"repo already present at {ROOT}")

# %%
sh(f"cd {ROOT} && pip install -e '.[dev,notebook]'")

# %%
sh(f"cd {ROOT} && python -m dataSyn selftest")

# %%
from dataSyn.orchestration.worker import run_smoke
from dataSyn.storage.fake import FakeStorage

storage = FakeStorage()
result = run_smoke(storage, worker_id="colab-dev", n_records=200)
print(result.to_dict())

# %% [markdown]
# ## What's next
#
# - `01_worker_dev.ipynb` — multi-batch worker run, dedup behavior, checkpoints.
# - `02_chaos_and_eval.ipynb` — run the chaos suite, bias/quality/license audit.
