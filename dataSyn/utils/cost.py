"""Per-model cost ledger.

The release gate blocks a release when ``CostLedger.cost_usd_total >
budget_usd``. The ledger is in-process; for multi-worker fairness the
supervisor reads it from storage on every batch and writes back a
checkpoint.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from dataSyn.models_schemas import CostLedger as _CostLedgerSchema


@dataclass
class CostLedger:
    budget_usd: float = 100.0
    per_model: dict[str, float] = field(default_factory=dict)
    cost_usd_total: float = 0.0
    blocked: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, model_id: str, usd: float) -> None:
        if usd <= 0:
            return
        with self._lock:
            self.cost_usd_total += usd
            self.per_model[model_id] = self.per_model.get(model_id, 0.0) + usd
            if self.cost_usd_total > self.budget_usd:
                self.blocked = True

    def snapshot(self) -> _CostLedgerSchema:
        with self._lock:
            return _CostLedgerSchema(
                cost_usd_total=self.cost_usd_total,
                budget_usd=self.budget_usd,
                per_model=dict(self.per_model),
                blocked=self.blocked,
            )

    def reset(self) -> None:
        with self._lock:
            self.cost_usd_total = 0.0
            self.per_model.clear()
            self.blocked = False


_GLOBAL = CostLedger()


def get_global() -> CostLedger:
    return _GLOBAL


def set_budget(usd: float) -> None:
    global _GLOBAL
    _GLOBAL = CostLedger(budget_usd=usd)


__all__ = ["CostLedger", "get_global", "set_budget"]
