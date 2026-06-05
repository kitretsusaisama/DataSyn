"""Chaos + eval walkthrough.

Run this after `01_worker_dev.ipynb` to exercise the failure paths and the
audit layers in a single sweep.
"""

# %%
from dataSyn.chaos import run_suite

rc = run_suite("phase0")
print("chaos rc:", rc)
assert rc == 0, "phase0 chaos suite failed"

# %%
import json
from pathlib import Path

from dataSyn.audit.bias import audit_bias
from dataSyn.audit.license import audit_license
from dataSyn.audit.quality import audit_quality
from dataSyn.orchestration.worker import run_smoke
from dataSyn.storage.fake import FakeStorage

storage = FakeStorage()
result = run_smoke(storage, worker_id="chaos-dev", n_records=200)
records = []
for key in storage.list("records/"):
    raw = storage.get(key)
    if raw is not None:
        records.append(json.loads(raw.decode("utf-8")))

print("bias:", audit_bias(records).record_count)
print("quality:", audit_quality(records).record_count)
print("license:", audit_license(records).record_count)
