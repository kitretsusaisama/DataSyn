"""In-process supervisor: N worker threads sharing one runtime.

The supervisor launches ``n_workers`` worker threads, each one calling
``run_worker`` against the same storage. The manifest CAS guarantees
exactly one winner per batch (G2), so the workers coordinate through the
manifest without a separate scheduler.

Restarts: when a worker dies with a ``TransientError`` or ``QuotaError``,
the supervisor restarts that thread up to ``max_restarts_per_worker``
times with exponential backoff. A ``PermanentError`` or repeated
``TRANSIENT_QUOTA`` marks the batch ``POISONED`` and the supervisor moves
on. The supervisor exits when:

- all workers report a clean drain (no more pending batches), or
- the ``ShutdownEvent`` is set, or
- every worker has hit its restart cap and the manifest is still
  non-terminal (we surface this as a non-zero return code).
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dataSyn.control_plane import ShutdownEvent
from dataSyn.errors import (
    DataSynError,
    ErrorClass,
    QuotaError,
    TransientError,
)
from dataSyn.logging import get_logger
from dataSyn.orchestration.worker import run_worker
from dataSyn.storage.base import Storage

log = get_logger("supervisor")


@dataclass
class SupervisorConfig:
    n_workers: int = 4
    max_restarts_per_worker: int = 5
    backoff_initial_s: float = 0.5
    backoff_max_s: float = 30.0
    drain_idle_s: float = 5.0  # how long to wait for new batches before declaring drain


@dataclass
class WorkerHandle:
    worker_id: str
    thread: threading.Thread
    restart_count: int = 0
    last_error: str = ""
    records_emitted: int = 0
    stopped: bool = False


@dataclass
class SupervisorResult:
    started: int = 0
    drained: int = 0
    poisoned: int = 0
    crashed: int = 0
    wallclock_s: float = 0.0
    per_worker: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started": self.started,
            "drained": self.drained,
            "poisoned": self.poisoned,
            "crashed": self.crashed,
            "wallclock_s": self.wallclock_s,
            "per_worker": dict(self.per_worker),
        }


def _backoff(attempt: int, initial: float, cap: float) -> float:
    return min(cap, initial * (2 ** max(0, attempt)))


def run_supervisor(
    storage: Storage,
    *,
    cfg: SupervisorConfig,
    shutdown: ShutdownEvent | None = None,
    worker_factory: Callable[[str, Storage, ShutdownEvent | None], Any] | None = None,
) -> SupervisorResult:
    """Start ``cfg.n_workers`` workers and coordinate them via the manifest.

    The ``worker_factory`` is the injection point for tests; in production
    it defaults to ``lambda wid, s, sd: run_worker(s, worker_id=wid, shutdown=sd)``.
    """
    if cfg.n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    shutdown = shutdown or ShutdownEvent()
    if worker_factory is None:
        worker_factory = lambda wid, s, sd: run_worker(s, worker_id=wid, shutdown=sd)  # noqa: E731

    handles: dict[str, WorkerHandle] = {}
    result = SupervisorResult()
    started_at = time.monotonic()

    def spawn(worker_id: str) -> WorkerHandle:
        h = WorkerHandle(worker_id=worker_id, thread=threading.Thread(
            target=_run_with_restart,
            args=(worker_id,),
            name=f"datasyn-worker-{worker_id}",
            daemon=True,
        ))
        handles[worker_id] = h
        h.thread.start()
        return h

    def _run_with_restart(worker_id: str) -> None:
        h = handles.get(worker_id)
        if h is None:
            return
        while not shutdown.is_set() and h.restart_count <= cfg.max_restarts_per_worker:
            try:
                worker_factory(worker_id, storage, shutdown)
                h.stopped = True
                return
            except (TransientError, QuotaError) as exc:
                h.last_error = str(exc)
                h.restart_count += 1
                wait = _backoff(h.restart_count, cfg.backoff_initial_s, cfg.backoff_max_s)
                log.warning(
                    "supervisor.worker.restart",
                    extra={"worker_id": worker_id, "attempt": h.restart_count, "wait_s": wait, "err": str(exc)},
                )
                if shutdown.wait(timeout=wait):
                    return
            except DataSynError as exc:
                if exc.error_class in (ErrorClass.TRANSIENT_NET, ErrorClass.TRANSIENT_QUOTA):
                    h.last_error = str(exc)
                    h.restart_count += 1
                    wait = _backoff(h.restart_count, cfg.backoff_initial_s, cfg.backoff_max_s)
                    log.warning("supervisor.worker.restart", extra={"worker_id": worker_id, "err": str(exc)})
                    if shutdown.wait(timeout=wait):
                        return
                else:
                    h.last_error = str(exc)
                    log.error("supervisor.worker.permanent", extra={"worker_id": worker_id, "err": str(exc), "tb": traceback.format_exc()})
                    return
            except Exception as exc:
                h.last_error = repr(exc)
                log.error("supervisor.worker.crash", extra={"worker_id": worker_id, "err": repr(exc), "tb": traceback.format_exc()})
                return

    for i in range(cfg.n_workers):
        wid = f"supervised-{i}-{int(time.time() * 1000) % 1000000}"
        spawn(wid)
        result.started += 1

    try:
        while not shutdown.is_set():
            alive = [h for h in handles.values() if h.thread.is_alive()]
            if not alive:
                break
            shutdown.wait(timeout=cfg.drain_idle_s)
    finally:
        if not shutdown.is_set():
            shutdown.set(reason="supervisor_drain")
        for h in handles.values():
            h.thread.join(timeout=10.0)

    result.wallclock_s = time.monotonic() - started_at
    for wid, h in handles.items():
        result.per_worker[wid] = {
            "stopped": h.stopped,
            "restarts": h.restart_count,
            "last_error": h.last_error,
        }
        if h.last_error:
            result.crashed += 1
        elif h.stopped:
            result.drained += 1
        else:
            result.poisoned += 1
    return result


__all__ = ["SupervisorConfig", "SupervisorResult", "run_supervisor"]
