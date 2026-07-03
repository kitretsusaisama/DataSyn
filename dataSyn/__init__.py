"""dataSyn â€" Colab-orchestrated synthetic dataset factory + QLoRA training + agent runtime."""

from __future__ import annotations

# Importing ``models_schemas`` triggers the @register_schema decorators, which
# populate the central schema registry. This must happen at package import so
# that ``dataSyn schema dump`` / ``dataSyn schema verify`` (and any consumer
# of ``registered_models()``) sees every StrictModel without the caller having
# to know about every module.
from dataSyn import models_schemas  # noqa: F401  (import for side effects)
from dataSyn import config_models  # noqa: F401  (import for side effects)

__version__ = "0.1.0"
