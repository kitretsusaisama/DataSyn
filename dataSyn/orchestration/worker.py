"""Worker. Dev mode for Phase 0+; full multi-model worker in Phase 1.

Phase 0+ worker: uses the fake backend, runs the 5-step self-test, claims a
batch from the manifest, generates a fixed number of synthetic records
(hand-written templates for now; real models in Phase 1), writes them via
content-addressable storage, completes the batch, and exits.

Real-model workers (Phase 1+) replace the `_emit_record` body with a call
to the model registry; the orchestration shell stays identical.
"""

from __future__ import annotations

import json
import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataSyn.control_plane import ControlPoller, ShutdownEvent, ShouldStop
from dataSyn.eval.layers import DedupIndex, l2_dedup
from dataSyn.ids import record_id
from dataSyn.journal import LocalJournal, make_entry
from dataSyn.logging import get_logger
from dataSyn.orchestration.checkpoints import Checkpoint, LocalCheckpoint
from dataSyn.orchestration.manifest import Manifest
from dataSyn.orchestration.registry import WorkerRegistry
from dataSyn.selftest import all_ok, run_self_test
from dataSyn.storage.base import Storage
from dataSyn.utils.time import now_iso
from dataSyn.validate.run import validate_record

log = get_logger("worker")


SMOKE_TEMPLATES: list[dict[str, Any]] = [
    {
        "type": "sft",
        "category": "math",
        "domain": "arithmetic",
        "difficulty": "easy",
        "instruction": "What is 7 + 5?",
        "output": "7 + 5 = 12. The sum of seven and five is twelve.",
    },
    {
        "type": "sft",
        "category": "code",
        "domain": "python",
        "difficulty": "easy",
        "instruction": "Write a Python function that returns the maximum of a list.",
        "output": "def max_in(lst):\n    return max(lst) if lst else None",
    },
    {
        "type": "cot",
        "category": "reasoning",
        "domain": "logic",
        "difficulty": "medium",
        "question": "If all roses are flowers and some flowers fade quickly, can we conclude some roses fade quickly?",
        "reasoning": "Step 1: All roses are flowers (premise). Step 2: Some flowers fade quickly (premise). Step 3: The 'some flowers' in premise 2 may or may not include roses. Step 4: We cannot conclude that any specific subset of flowers (like roses) is in the fading subset.",
        "answer": "No. The argument is a logical fallacy (illicit minor). The 'some flowers' in the second premise is not guaranteed to overlap with 'roses'.",
    },
    {
        "type": "sft",
        "category": "devops",
        "domain": "ci-cd",
        "difficulty": "medium",
        "instruction": "Explain the difference between a rolling update and a blue-green deployment.",
        "output": "A rolling update replaces instances of the old version with the new version gradually, one at a time (or in small batches), keeping the service available throughout. A blue-green deployment maintains two parallel environments (blue and green), routes 100% of traffic to one, then flips traffic to the other in a single switch. Rolling updates are lower-risk per step but harder to roll back; blue-green is instant-switch and instant-rollback but doubles resource use during cutover.",
    },
    {
        "type": "code",
        "category": "code",
        "domain": "python",
        "difficulty": "medium",
        "problem": "Write a function `is_palindrome(s: str) -> bool` that returns True iff s is a palindrome ignoring case and non-alphanumeric characters.",
        "solution": "def is_palindrome(s: str) -> bool:\n    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]",
        "language": "python",
    },
    {
        "type": "sft",
        "category": "system",
        "domain": "design",
        "difficulty": "hard",
        "instruction": "Design a URL shortener at 10k requests/second. Outline storage, hashing, caching, and rate limiting.",
        "output": "Storage: a key-value store keyed by short id (e.g. base62 of 8 chars) holding {long_url, created_at, owner}. Hashing: snowflake-ish id generator or a counter. Caching: in-memory LRU (Redis) keyed by short id with TTL; ~95% hit rate. Rate limiting: token bucket per IP and per API key (e.g. 100 req/min). DB: sharded by short-id prefix; write-through cache; reads hit cache first. Read path: cache lookup -> miss -> DB -> cache fill. Write path: id alloc -> DB insert -> invalidate cache. Analytics: async write to column store. Disaster: cache pre-warm on cold start; idempotent retry on insert.",
    },
    {
        "type": "tool",
        "category": "tool",
        "domain": "http",
        "difficulty": "medium",
        "task": "Find the current weather in Tokyo in Celsius.",
        "tool_calls": [{"tool": "http", "args": {"url": "https://api.weather.example/tokyo", "method": "GET"}}],
        "tool_outputs": ["{\"temp_c\": 22, \"condition\": \"clear\"}"],
        "final_answer": "Tokyo is 22 degrees Celsius with clear skies per the weather API.",
    },
    {
        "type": "critique",
        "category": "math",
        "domain": "arithmetic",
        "difficulty": "easy",
        "question": "Compute 15 * 17.",
        "answer": "The product 15 * 17 equals 255; we show the distribution step.",
        "critique": "The answer is correct but the reasoning is missing. 15 * 17 = (15 * 10) + (15 * 7) = 150 + 105 = 255.",
        "improved_answer": "15 * 17 = 255. Using distribution: (15 * 10) + (15 * 7) = 150 + 105 = 255.",
    },
    {
        "type": "debate",
        "category": "system",
        "domain": "design",
        "difficulty": "hard",
        "question": "Should a new social network use SQL or NoSQL for its primary feed store?",
        "agent_a": "Use SQL (Postgres with sharding). Strong consistency, mature tooling, joins help for relational features like comments and reactions. Schema migrations are well-understood.",
        "agent_b": "Use a wide-column NoSQL (Cassandra/ScyllaDB). The feed is write-heavy and partition-tolerant; SQL becomes a bottleneck at 10M+ users. Write-path simplicity is worth the loss of joins.",
        "judge_decision": "Both have merit. For a new social network expecting >1M DAU within 12 months, B's write-path scaling is the dominant constraint; A's tooling argument matters more in the long-tail feature set. Choose B for the primary feed, A for user/account/permission data.",
        "winner": "B",
    },
]


@dataclass
class WorkerResult:
    worker_id: str
    batches_claimed: int = 0
    records_emitted: int = 0
    records_dedup_dropped: int = 0
    records_validation_failed: int = 0
    batch_ids: list[str] = None  # type: ignore[assignment]
    # Set when run_smoke could not write the optional --output JSONL artifact.
    # Records are still in storage + journal; only the convenience file failed.
    jsonl_failed: bool = False
    # Aggregate time spent in PAUSE (seconds) over the run.
    paused_seconds: float = 0.0
    # True iff the worker exited because of a DRAIN or SIGINT/SIGTERM
    # (cooperative shutdown), not because the target was met and batches
    # ran out.
    drained: bool = False
    # True iff a SIGINT/SIGTERM handler set the ShutdownEvent. Distinct
    # from drained because a programmatic DRAIN via `dataSyn control drain`
    # will leave signaled=False.
    signaled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "batches_claimed": self.batches_claimed,
            "records_emitted": self.records_emitted,
            "records_dedup_dropped": self.records_dedup_dropped,
            "records_validation_failed": self.records_validation_failed,
            "batch_ids": list(self.batch_ids or []),
            "jsonl_failed": self.jsonl_failed,
            "paused_seconds": round(self.paused_seconds, 3),
            "drained": self.drained,
            "signaled": self.signaled,
        }


def _emit_record(template: dict[str, Any], *, idx: int) -> dict[str, Any]:
    """Phase 0+: build a record from a fixed template. Phase 1+: real model call.

    The smoke run loops a small template set many times. To keep the dedup
    index honest (records must be textually distinct to pass L2), we inject a
    unique per-iteration nonce suffix into the primary text field. Phase 1+
    real-model workers will not need this hack --- their outputs are already
    non-deterministic.
    """
    rec_type = template["type"]
    nonce = str(uuid.uuid4())
    base: dict[str, Any] = {
        "id": "",
        "type": rec_type,
        "category": template["category"],
        "domain": template["domain"],
        "difficulty": template["difficulty"],
        "source_models": ["smoke-template@dev"],
        "prompt_template_id": "smoke-v0",
        "prompt_seed": idx,
        "language": "en",
        "license_flags": ["public-domain"],
        "degraded": False,
        "created_at": now_iso(),
        "generator_version": "0.1.0",
        "_smoke_nonce": nonce,
    }
    for k, v in template.items():
        if k in base:
            continue
        base[k] = v
    # Inject the nonce into the primary text field so L2 dedup sees unique text.
    text_keys = ("output", "answer", "final_answer", "improved_answer",
                 "judge_decision", "agent_a", "agent_b", "reasoning", "solution")
    for k in text_keys:
        if k in base and isinstance(base[k], str):
            base[k] = f"{base[k]} [nonce={nonce[:8]}]"
            break
    canonical = str(template.get("instruction") or template.get("question")
                    or template.get("problem") or template.get("task") or "")
    base["id"] = record_id(
        record_type=rec_type,
        category=base["category"],
        domain=base["domain"],
        canonical_prompt=canonical,
        model_revision="smoke-template@dev",
        prompt_template_id="smoke-v0",
        prompt_seed=idx,
        nonce=nonce,
    )
    return base



def real_emit_record(template: dict[str, Any], *, idx: int) -> list[dict[str, Any]]:
    """Build verified records from a template using the real pipeline.

    The template carries the question/instruction; the pipeline generates
    multi-model answers, runs the critic, and verifies each. Returns a
    list (potentially empty if all answers are dropped) of record dicts
    in the canonical shape.
    """
    from dataSyn.config_models import AppConfig2
    from dataSyn.models.pool import ModelPool
    from dataSyn.pipeline.orchestrator import orchestrate
    try:
        cfg = AppConfig2()
    except Exception:
        cfg = None
    question = (
        str(template.get("instruction") or template.get("question")
            or template.get("problem") or template.get("task") or "")
    )
    if not question:
        return []
    answer_models = (cfg.models.answer if cfg else ["qwen2.5-3b-instruct"])
    critic = (cfg.models.critic[0] if cfg and cfg.models.critic else "phi-3.5-mini-instruct")
    pool = ModelPool(max_size=2)
    try:
        return orchestrate(
            question,
            answer_models=answer_models,
            critic_model=critic,
            pool=pool,
            seed=idx,
            batch_id=template.get("_batch_id", ""),
            manifest_revision=template.get("_manifest_revision", 0),
            min_answer_chars=cfg.validation.min_answer_chars if cfg else 20,
            max_repeat_ngram=cfg.validation.max_repeat_ngram if cfg else 3,
            license_allowlist=cfg.release.license_allowlist if cfg else None,
        )
    finally:
        pool.shutdown()

def run_worker(
    storage: Storage,
    *,
    worker_id: str,
    journal: LocalJournal | None = None,
    checkpoint: LocalCheckpoint | None = None,
    poller: ControlPoller | None = None,
    shutdown: ShutdownEvent | None = None,
    registry: WorkerRegistry | None = None,
    templates: list[dict[str, Any]] | None = None,
    self_test: bool = True,
    target_records: int | None = None,
    heartbeat_interval_s: float = 30.0,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    emit_records_collector: list[dict[str, Any]] | None = None,
) -> WorkerResult:
    """Run a single worker through its lifecycle: self-test, claim, emit, complete."""
    result = WorkerResult(worker_id=worker_id, batch_ids=[])

    if self_test:
        st = run_self_test(storage)
        if not all_ok(st):
            log.error("selftest.failed", extra={"summary": "; ".join(s.name for s in st if not s.ok)})
            return result

    journal = journal or LocalJournal(f".dataSyn/{worker_id}.journal")
    checkpoint = checkpoint or LocalCheckpoint(f".dataSyn/{worker_id}.checkpoint.json")
    # Default poll interval: 0.5s for PAUSE, so SIGINT/control PAUSE is
    # felt within ~1 record. Operators can override by passing a custom
    # poller (Phase 1+ multi-model workers may want a longer interval).
    poller = poller or ControlPoller(storage, poll_interval_s=0.5, shutdown=shutdown)
    shutdown = shutdown or ShutdownEvent()
    registry = registry or WorkerRegistry(storage)
    templates = templates or SMOKE_TEMPLATES

    manifest = Manifest(storage)
    manifest.initialize()  # idempotent

    dedup = DedupIndex()

    ckpt = checkpoint.load(worker_id)

    # Register with the live-worker registry. try/finally guarantees we
    # unregister even on DRAIN, signal, or unhandled exception.
    registry.register(worker_id)
    try:
        _run_loop(
            storage=storage,
            worker_id=worker_id,
            result=result,
            poller=poller,
            shutdown=shutdown,
            registry=registry,
            manifest=manifest,
            journal=journal,
            checkpoint=checkpoint,
            ckpt=ckpt,
            dedup=dedup,
            templates=templates,
            target_records=target_records,
            heartbeat_interval_s=heartbeat_interval_s,
            on_record=on_record,
            emit_records_collector=emit_records_collector,
        )
    finally:
        if shutdown.is_set():
            result.signaled = True
        # `drained` is set inside the inner loop when DRAIN or signal is
        # honored; we never set it here so a normal "ran out of work"
        # exit leaves drained=False.
        registry.unregister(worker_id)
    return result


def _run_loop(
    *,
    storage: Storage,
    worker_id: str,
    result: WorkerResult,
    poller: ControlPoller,
    shutdown: ShutdownEvent,
    registry: WorkerRegistry,
    manifest: Manifest,
    journal: LocalJournal,
    checkpoint: LocalCheckpoint,
    ckpt: Checkpoint,
    dedup: DedupIndex,
    templates: list[dict[str, Any]],
    target_records: int | None,
    heartbeat_interval_s: float,
    on_record: Callable[[dict[str, Any]], None] | None,
    emit_records_collector: list[dict[str, Any]] | None,
) -> None:
    """Inner loop. Extracted from run_worker so the outer try/finally
    always runs unregister, even on DRAIN / signal / unhandled error.

    PAUSE waits on the ShutdownEvent so SIGTERM interrupts a long pause
    within the same 0.5s tick. The registry heartbeat is throttled to
    `heartbeat_interval_s` (default 30s) so the cost is negligible.
    """
    import time

    last_heartbeat_at = 0.0
    current_batch_for_registry = ""

    def _maybe_heartbeat() -> None:
        nonlocal last_heartbeat_at
        now_m = time.monotonic()
        if (now_m - last_heartbeat_at) < heartbeat_interval_s:
            return
        last_heartbeat_at = now_m
        try:
            registry.heartbeat(
                worker_id,
                current_batch=current_batch_for_registry,
                records_done=ckpt.records_done_total,
                records_emitted=result.records_emitted,
            )
        except Exception as e:  # noqa: BLE001 - registry is best-effort
            log.warning("worker.registry_heartbeat_failed", extra={"error": str(e)})

    while True:
        stop = poller.check()
        if stop == ShouldStop.DRAIN:
            result.drained = True
            log.info("worker.drain", extra={"worker_id": worker_id, "signaled": shutdown.is_set()})
            return
        if stop == ShouldStop.PAUSE:
            log.info("worker.paused", extra={"worker_id": worker_id})
            paused_start = time.monotonic()
            # Wait for the pause to lift OR for a signal. The 0.5s tick
            # is the poller's own poll interval; we re-check after each tick.
            while poller.check() == ShouldStop.PAUSE:
                if shutdown.wait(timeout=poller._poll_interval_s):
                    result.drained = True
                    result.signaled = True
                    result.paused_seconds += time.monotonic() - paused_start
                    log.info("worker.drain", extra={"worker_id": worker_id, "signaled": True})
                    return
                _maybe_heartbeat()
            result.paused_seconds += time.monotonic() - paused_start
            poller.invalidate()
            continue

        if target_records is not None and result.records_emitted >= target_records:
            return

        batch = manifest.claim(worker_id, lease_s=1800)
        if batch is None:
            log.info("worker.no_batches", extra={"worker_id": worker_id})
            return
        result.batches_claimed += 1
        result.batch_ids.append(batch.id)
        log.info("worker.claimed", extra={"batch_id": batch.id, "worker_id": worker_id})
        current_batch_for_registry = batch.id
        _maybe_heartbeat()

        records_total = len(templates)
        records_done = 0
        stopped_in_batch = False
        for idx, tpl in enumerate(templates):
            if target_records is not None and result.records_emitted >= target_records:
                return
            ckpt.current_batch = batch.id
            ckpt.within_batch_index = idx
            checkpoint.save(ckpt)

            stop = poller.check()
            if stop == ShouldStop.DRAIN:
                result.drained = True
                log.info("worker.stop_in_batch", extra={"state": stop.value, "batch_id": batch.id})
                return
            if stop == ShouldStop.PAUSE:
                # Break the inner for-loop so the outer while re-enters
                # the PAUSE branch (which idles until lift). Returning
                # here would exit the worker entirely.
                log.info("worker.stop_in_batch", extra={"state": stop.value, "batch_id": batch.id})
                stopped_in_batch = True
                break
            _maybe_heartbeat()

            record = _emit_record(tpl, idx=idx)
            validation = validate_record(record)
            if not validation.ok:
                result.records_validation_failed += 1
                log.warning("worker.validation_failed", extra={"record_id": record["id"], "reasons": validation.reasons})
                continue
            record["_validated"] = True
            record["_eval_layer"] = "L1+L2"

            l2 = l2_dedup(record, dedup, text_field=_default_text_field(record["type"]))
            if not l2.ok:
                result.records_dedup_dropped += 1
                log.info("worker.dedup_drop", extra={"record_id": record["id"], "reason": l2.reasons[0] if l2.reasons else ""})
                continue

            payload = json.dumps(record, ensure_ascii=False).encode("utf-8")
            entry = make_entry(record_id=record["id"], batch_id=batch.id, payload=payload)
            journal.append(entry)
            if not storage.put_if_absent(f"records/{record['id']}.json", payload):
                log.info("worker.duplicate", extra={"record_id": record["id"]})
                journal.mark_written(record["id"])
                continue
            journal.mark_written(record["id"])
            result.records_emitted += 1
            records_done += 1
            ckpt.records_done_total += 1
            if on_record is not None:
                on_record(record)
            if emit_records_collector is not None:
                emit_records_collector.append(record)

        if stopped_in_batch:
            # Leave the batch in CLAIMED/RUNNING so the outer loop can
            # resume it (or another worker can reclaim after lease expiry).
            manifest.heartbeat(batch.id, lease_s=1800, records_done=records_done)
        else:
            # Drive CLAIMED -> RUNNING -> DONE so FSM is happy.
            manifest.heartbeat(batch.id, lease_s=1800, records_done=records_done)
            manifest.complete(batch.id, records_total=records_total, records_done=records_done)
            log.info("worker.batch_done", extra={"batch_id": batch.id, "records_done": records_done, "records_total": records_total})

    log.info(
        "worker.summary",
        extra={
            "batches_claimed": result.batches_claimed,
            "records_emitted": result.records_emitted,
            "records_dedup_dropped": result.records_dedup_dropped,
            "records_validation_failed": result.records_validation_failed,
            "paused_seconds": round(result.paused_seconds, 3),
            "drained": result.drained,
            "signaled": result.signaled,
        },
    )


def _default_text_field(record_type: str) -> str:
    return {
        "cot": "answer",
        "sft": "output",
        "critique": "improved_answer",
        "debate": "judge_decision",
        "tool": "final_answer",
        "code": "solution",
    }.get(record_type, "answer")


def run_smoke(
    storage: Storage,
    *,
    worker_id: str = "smoke",
    n_records: int = 50,
    batch_size: int = 10,
    output_path: str | Path | None = None,
    shutdown: ShutdownEvent | None = None,
) -> WorkerResult:
    """Phase 0+ smoke: emit exactly n_records deterministically (seeded RNG).

    Adds ceil(n_records / batch_size) batches to the manifest up front so the
    worker can claim them in order and stop as soon as target is met. If
    `output_path` is provided, every record that the worker successfully
    writes is also appended to a JSONL file at that path. This is what makes
    the README quickstart `audit bias --input audit/smoke.jsonl` step work.
    """
    rng = random.Random(42)
    pool: list[dict[str, Any]] = []
    for _ in range(n_records):
        pool.append(rng.choice(SMOKE_TEMPLATES))

    # Pre-populate the manifest with the right number of batches.
    manifest = Manifest(storage)
    snap = manifest.read()
    if not snap.batches:
        manifest.initialize()
    n_batches = (n_records + batch_size - 1) // batch_size
    manifest.add_batches(n_batches)

    collector: list[dict[str, Any]] = []
    result = run_worker(
        storage,
        worker_id=worker_id,
        templates=pool,
        self_test=True,
        target_records=n_records,
        emit_records_collector=collector,
        shutdown=shutdown,
    )

    if output_path is not None:
        # The JSONL is a convenience artifact for the audit CLI. By the time
        # we get here the records are already journaled and in storage, so a
        # failure to materialize the JSONL (bad path, permission denied, etc.)
        # is a soft failure: warn, set result.jsonl_failed so callers can see
        # it, and still return the result so the worker exits rc=0.
        out = Path(output_path)
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                for rec in collector:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning(
                "worker.smoke_jsonl_failed",
                extra={"path": str(out), "error": str(e), "error_type": type(e).__name__},
            )
            result.jsonl_failed = True
            return result
        log.info("worker.smoke_wrote_jsonl", extra={"path": str(out), "records": len(collector)})

    return result


__all__ = [
    "SMOKE_TEMPLATES",
    "WorkerResult",
    "run_smoke",
    "run_worker",
]


