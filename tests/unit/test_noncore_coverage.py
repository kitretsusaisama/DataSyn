"""Unit tests for the v2 noncore coverage floor.

These tests push the noncore subset (orchestration, pipeline, train, agent,
dedup, curriculum, models, release, replay, provenance, license, utils)
toward the 60% gate. The smallest modules are tested first; larger modules
are covered in subsequent turns.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# utils.cost
# ---------------------------------------------------------------------------


def test_cost_ledger_add_and_budget_block() -> None:
    from dataSyn.utils.cost import CostLedger

    led = CostLedger(budget_usd=1.0)
    led.add("gpt2", 0.4)
    assert led.cost_usd_total == pytest.approx(0.4)
    assert led.per_model["gpt2"] == pytest.approx(0.4)
    assert led.blocked is False
    led.add("gpt2", 0.7)  # total now 1.1, exceeds budget
    assert led.blocked is True
    assert led.cost_usd_total == pytest.approx(1.1)


def test_cost_ledger_ignores_non_positive() -> None:
    from dataSyn.utils.cost import CostLedger
    led = CostLedger(budget_usd=10.0)
    led.add("gpt2", 0.0)
    led.add("gpt2", -1.0)
    assert led.cost_usd_total == 0.0
    assert led.per_model == {}


def test_cost_ledger_snapshot_returns_strict_schema() -> None:
    from dataSyn.utils.cost import CostLedger
    from dataSyn.models_schemas import CostLedger as CostLedgerSchema
    led = CostLedger(budget_usd=2.0)
    led.add("m1", 0.5)
    snap = led.snapshot()
    assert isinstance(snap, CostLedgerSchema)
    assert snap.cost_usd_total == pytest.approx(0.5)
    assert snap.budget_usd == 2.0
    assert snap.per_model == {"m1": pytest.approx(0.5)}
    assert snap.blocked is False


def test_cost_ledger_reset() -> None:
    from dataSyn.utils.cost import CostLedger
    led = CostLedger(budget_usd=1.0)
    led.add("m1", 0.9)
    led.add("m1", 0.2)
    assert led.blocked is True
    led.reset()
    assert led.cost_usd_total == 0.0
    assert led.per_model == {}
    assert led.blocked is False


def test_cost_ledger_global_singleton_and_set_budget() -> None:
    from dataSyn.utils import cost
    from dataSyn.utils.cost import CostLedger
    g1 = cost.get_global()
    assert isinstance(g1, CostLedger)
    cost.set_budget(usd=42.0)
    g2 = cost.get_global()
    assert g2 is not g1
    assert g2.budget_usd == 42.0


# ---------------------------------------------------------------------------
# utils.retry
# ---------------------------------------------------------------------------


def test_retry_transient_eventually_succeeds() -> None:
    from dataSyn.errors import TransientError
    from dataSyn.utils.retry import retry_transient

    calls = {"n": 0}

    def flaky() -> int:
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("transient")
        return 99

    assert retry_transient(flaky, max_attempts=5) == 99
    assert calls["n"] == 3


def test_retry_transient_gives_up_after_max() -> None:
    from dataSyn.errors import TransientError
    from dataSyn.utils.retry import retry_transient

    calls = {"n": 0}

    def always_fails() -> None:
        calls["n"] += 1
        raise TransientError("nope")

    with pytest.raises(TransientError):
        retry_transient(always_fails, max_attempts=3)
    assert calls["n"] == 3


def test_retry_does_not_retry_fatal_error() -> None:
    from dataSyn.errors import FatalError
    from dataSyn.utils.retry import retry_transient

    calls = {"n": 0}

    def boom() -> None:
        calls["n"] += 1
        raise FatalError("nope")

    with pytest.raises(FatalError):
        retry_transient(boom, max_attempts=5)
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# utils.time
# ---------------------------------------------------------------------------


def test_now_iso_is_utc_z_suffix() -> None:
    from dataSyn.utils.time import now_iso, monotonic_s
    s = now_iso()
    assert s.endswith("Z")
    assert "T" in s
    # The monotonic_s should increase over a short sleep.
    a = monotonic_s()
    time.sleep(0.001)
    b = monotonic_s()
    assert b >= a


# ---------------------------------------------------------------------------
# utils.ratelimit
# ---------------------------------------------------------------------------


def test_token_bucket_rejects_invalid_params() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    with pytest.raises(ValueError):
        TokenBucket(tokens_per_s=0, burst=10)
    with pytest.raises(ValueError):
        TokenBucket(tokens_per_s=1, burst=0)


def test_token_bucket_consume_basic() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    b = TokenBucket(tokens_per_s=1, burst=3)
    assert b.consume() is True
    assert b.consume() is True
    assert b.consume() is True
    assert b.consume() is False  # bucket empty


def test_token_bucket_consume_ignores_zero_and_rejects_over_burst() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    b = TokenBucket(tokens_per_s=1, burst=2)
    assert b.consume(0) is True
    assert b.consume(3) is False  # request > burst
    assert b.consume(2) is True


def test_token_bucket_refills_over_time() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    b = TokenBucket(tokens_per_s=100, burst=1)
    assert b.consume() is True
    assert b.consume() is False
    # Force the refill path: backdate last_refill.
    b.last_refill = time.monotonic() - 1.0
    assert b.consume() is True


def test_token_bucket_acquire_with_timeout() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    b = TokenBucket(tokens_per_s=100, burst=1)
    assert b.acquire(timeout=1.0) is True
    # Second acquire must wait briefly and succeed (refill rate is fast).
    assert b.acquire(timeout=2.0) is True


def test_token_bucket_acquire_timeout() -> None:
    from dataSyn.utils.ratelimit import TokenBucket
    b = TokenBucket(tokens_per_s=0.0001, burst=1)
    b.consume()
    # No time for a refill in 0.05s.
    assert b.acquire(timeout=0.05) is False


def test_rate_limiter_configure_and_consume_unknown_model() -> None:
    from dataSyn.utils.ratelimit import RateLimiter
    rl = RateLimiter()
    # Unknown model always returns True (no bucket configured).
    assert rl.consume("unknown") is True
    assert rl.acquire("unknown", timeout=0.0) is True
    rl.configure("gpt2", tokens_per_s=1, burst=1)
    assert rl.consume("gpt2") is True
    assert rl.consume("gpt2") is False


def test_rate_limiter_snapshot_shape() -> None:
    from dataSyn.utils.ratelimit import RateLimiter
    rl = RateLimiter()
    rl.configure("gpt2", tokens_per_s=2, burst=5)
    snap = rl.snapshot()
    assert "gpt2" in snap
    info = snap["gpt2"]
    assert info["tokens_per_s"] == 2
    assert info["burst"] == 5
    assert info["tokens"] == 5


# ---------------------------------------------------------------------------
# utils.redaction
# ---------------------------------------------------------------------------


def test_redaction_secrets_and_pii() -> None:
    from dataSyn.utils.redaction import redact
    text = "api_key=AKIAABCDEFGHIJKLMNOP, bearer xyz123, foo sk-abcdef0123456789abcdef0123, ghp_abcdefghijklmnopqrstuvwxyz0123456789, me@example.com, 123-45-6789"
    out = redact(text)
    assert "AKIAABCDEFGHIJKLMNOP" not in out
    assert "xyz123" not in out
    assert "sk-abcdef0123456789abcdef0123" not in out
    assert "ghp_abcdefghijklmnopqrstuvwxyz0123456789" not in out
    assert "me@example.com" not in out
    assert "123-45-6789" not in out
    assert "[REDACTED-SECRET]" in out
    assert "[REDACTED-PII]" in out


def test_redaction_with_pii_disabled() -> None:
    from dataSyn.utils.redaction import redact
    out = redact("me@example.com", pii=False, secrets=False)
    assert "me@example.com" in out


# ---------------------------------------------------------------------------
# provenance.inspect
# ---------------------------------------------------------------------------


def test_inspect_record_missing(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.provenance.inspect import inspect_record
    s = FakeStorage()
    out = inspect_record("missing", storage=s)
    assert out == {"record_id": "missing", "found": False}


def test_inspect_record_full(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.provenance.inspect import inspect_record
    s = FakeStorage()
    rec = {
        "id": "r1",
        "type": "sft",
        "category": "code",
        "domain": "python",
        "difficulty": "medium",
        "provenance": {
            "prompt_template_id": "pt-1",
            "model_revision": "gpt2@abc",
            "seed": 7,
            "batch_id": "b-1",
            "manifest_revision": 1,
            "span_id": "span-1",
        },
        "source_models": ["a", "b"],
        "license": {"spdx_id": "mit"},
        "l3_score": 4.0,
        "l4_agreement": 0.9,
        "dedup_cluster_id": "c-1",
        "bias_tags": ["gender"],
    }
    s.put("records/r1.json", json.dumps(rec).encode("utf-8"))
    out = inspect_record("r1", storage=s)
    assert out["found"] is True
    assert out["category"] == "code"
    assert out["prompt_template"] == "pt-1"
    assert out["batch_id"] == "b-1"


def test_inspect_batch_filters_by_batch_id(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.provenance.inspect import inspect_batch
    s = FakeStorage()
    rec1 = {"id": "r1", "provenance": {"batch_id": "b-1"}}
    rec2 = {"id": "r2", "provenance": {"batch_id": "b-2"}}
    s.put("records/r1.json", json.dumps(rec1).encode("utf-8"))
    s.put("records/r2.json", json.dumps(rec2).encode("utf-8"))
    out = inspect_batch("b-1", storage=s)
    assert out["batch_id"] == "b-1"
    assert len(out["records"]) == 1
    assert out["records"][0]["record_id"] == "r1"


# ---------------------------------------------------------------------------
# license
# ---------------------------------------------------------------------------


def test_license_enforce_allowlist_violation() -> None:
    from dataSyn.errors import LicenseError
    from dataSyn.license import enforce, load_policy
    p = load_policy(allowlist=["mit"])
    rec = {"id": "r1", "license": {"spdx_id": "gpl-3.0"}}
    with pytest.raises(LicenseError):
        enforce(rec, p)


def test_license_enforce_denied_flag() -> None:
    from dataSyn.errors import LicenseError
    from dataSyn.license import enforce, load_policy
    p = load_policy(allowlist=["mit"], denied_flags=["no-derivatives"])
    rec = {"id": "r1", "license": {"spdx_id": "mit", "flags": ["no-derivatives"]}}
    with pytest.raises(LicenseError):
        enforce(rec, p)


def test_license_enforce_missing_license_dict() -> None:
    from dataSyn.errors import LicenseError
    from dataSyn.license import enforce
    rec = {"id": "r1", "license": "not-a-dict"}
    with pytest.raises(LicenseError):
        enforce(rec)


def test_license_enforce_passes_default() -> None:
    from dataSyn.license import enforce
    rec = {"id": "r1", "license": {"spdx_id": "mit", "flags": []}}
    enforce(rec)  # no exception


# ---------------------------------------------------------------------------
# curriculum
# ---------------------------------------------------------------------------


def test_curriculum_difficulty_short_answer() -> None:
    from dataSyn.curriculum.difficulty import difficulty_score, reset_window
    reset_window()
    label = difficulty_score({"category": "code", "answer": "yes", "l3_score": 0})
    assert label.label in {"easy", "medium", "hard"}


def test_curriculum_difficulty_long_answer() -> None:
    from dataSyn.curriculum.difficulty import difficulty_score, reset_window
    from dataSyn.curriculum.difficulty import _ROLLING
    reset_window()
    # Seed the rolling window with many short answers so the long one
    # becomes an outlier.
    for _ in range(20):
        _ROLLING.update("code", 10)
    long_answer = "x" * 5000
    label = difficulty_score({"category": "code", "answer": long_answer, "l3_score": 0})
    assert label.label in {"easy", "medium", "hard"}
    assert label.kappa >= 0


def test_curriculum_difficulty_with_source_answers() -> None:
    from dataSyn.curriculum.difficulty import difficulty_score, reset_window
    reset_window()
    rec = {
        "category": "code",
        "answer": "the answer is 42",
        "l3_score": 4,
        "source_answers": {
            "m1": "42",
            "m2": "42",
            "m3": "the answer is 42",
        },
    }
    label = difficulty_score(rec)
    assert label.label in {"easy", "medium", "hard"}


def test_curriculum_metadata_enrich() -> None:
    from dataSyn.curriculum.metadata import enrich
    from dataSyn.curriculum.difficulty import reset_window
    reset_window()
    rec = {"id": "r1", "category": "code", "answer": "x" * 100}
    out = enrich(rec, bias_tags=["gender"])
    assert out["id"] == "r1"
    assert "difficulty" in out
    assert out["bias_tags"] == ["gender"]


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def test_replay_batch_returns_byte_identical_for_stable_storage() -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.replay.replay import replay_batch
    s = FakeStorage()
    rec = {"id": "r1", "answer": "x", "provenance": {"batch_id": "b-1"}}
    s.put("records/r1.json", json.dumps(rec, sort_keys=True).encode("utf-8"))
    rep = replay_batch("b-1", storage=s)
    assert rep.batch_id == "b-1"
    assert rep.records == 1
    assert rep.byte_identical is True
    assert rep.divergence_rate == 0.0


def test_replay_batch_skips_non_matching() -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.replay.replay import replay_batch
    s = FakeStorage()
    s.put("records/r1.json", json.dumps({"id": "r1", "provenance": {"batch_id": "other"}}).encode("utf-8"))
    rep = replay_batch("b-1", storage=s)
    assert rep.records == 0
    assert rep.byte_identical is False

# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def test_models_registry_lookup_known_and_unknown() -> None:
    from dataSyn.models.registry import REGISTRY, lookup
    for short_id in REGISTRY:
        info = lookup(short_id)
        assert "hf_repo" in info
        assert "license" in info
    with pytest.raises(KeyError):
        lookup("nonexistent-model")


def test_models_loader_cost_per_1k_known_and_default() -> None:
    from dataSyn.models.loader import cost_per_1k_tokens_usd
    assert cost_per_1k_tokens_usd("qwen2.5-3b-instruct") == 0.0002
    assert cost_per_1k_tokens_usd("unknown-model") == 0.0001


def test_models_loader_resolve_revision() -> None:
    from dataSyn.models.loader import _resolve_revision
    # Explicit request is honored.
    assert _resolve_revision({"revision": "abc123"}, "explicit-sha") == "explicit-sha"
    # "auto" falls back to entry.revision or "main".
    assert _resolve_revision({}, "auto") == "main"
    assert _resolve_revision({"revision": "entry-sha"}, "auto") == "entry-sha"
    # Any non-"auto" value passes through.
    assert _resolve_revision({}, "anything-else") == "anything-else"


def test_models_pool_rejects_zero_size() -> None:
    from dataSyn.models.pool import ModelPool
    with pytest.raises(ValueError):
        ModelPool(max_size=0)


def test_models_pool_lru_with_mocked_load() -> None:
    from dataSyn.models.pool import ModelPool
    pool = ModelPool(max_size=2)
    # Patch load_model so we don't need torch.
    calls = {"n": 0}
    def fake_load(short_id: str, *, quantize: str = "none") -> dict[str, object]:
        calls["n"] += 1
        return {"model": f"model-{short_id}-{quantize}", "tokenizer": None}
    with patch("dataSyn.models.pool.load_model", side_effect=fake_load):
        m1 = pool.acquire("a", "none")
        m2 = pool.acquire("b", "none")
        assert m1["model"] == "model-a-none"
        assert m2["model"] == "model-b-none"
        # Re-acquiring an already-cached model does not re-load.
        m1b = pool.acquire("a", "none")
        assert m1b is m1
        assert calls["n"] == 2
    pool.shutdown()


def test_models_pool_eviction_when_full() -> None:
    from dataSyn.models.pool import ModelPool
    pool = ModelPool(max_size=1)
    loads: list[str] = []
    def fake_load(short_id: str, *, quantize: str = "none") -> dict[str, object]:
        loads.append(short_id)
        return {"model": f"m-{short_id}", "tokenizer": None}
    with patch("dataSyn.models.pool.load_model", side_effect=fake_load):
        pool.acquire("a", "none")
        pool.acquire("b", "none")  # evicts "a"
        pool.acquire("a", "none")  # must reload "a"
    assert loads == ["a", "b", "a"]
    pool.shutdown()


def test_models_pool_release_does_not_raise() -> None:
    from dataSyn.models.pool import ModelPool
    pool = ModelPool(max_size=2)
    with patch("dataSyn.models.pool.load_model", return_value={"model": "x", "tokenizer": None}):
        pool.acquire("a", "none")
        pool.acquire("b", "none")
        # release moves the key to the end of the LRU.
        pool.release("a", "none")
        assert ("a", "none") in pool._cache
        # Releasing an unknown key is a no-op.
        pool.release("never-loaded", "none")
    pool.shutdown()


def test_models_inference_prompt_cache_metrics() -> None:
    from dataSyn.models import inference
    # Reset the module-level cache counters.
    inference._PROMPT_CACHE.clear()
    inference._PROMPT_CACHE_HITS = 0
    inference._PROMPT_CACHE_MISSES = 0
    # The module exposes a histogram / gauge definitions; just import them.
    assert inference.generate_latency_seconds is not None
    assert inference.tokens_per_s is not None


# ---------------------------------------------------------------------------
# orchestration.locks (deprecated)
# ---------------------------------------------------------------------------


def test_orchestration_locks_raises_fatal() -> None:
    """The deprecated file-flag locks must raise FatalError when called."""
    from dataSyn.errors import FatalError
    from dataSyn.orchestration import locks
    with pytest.raises(FatalError):
        locks.acquire_lock()
    with pytest.raises(FatalError):
        locks.release_lock()


# ---------------------------------------------------------------------------
# orchestration.signals
# ---------------------------------------------------------------------------


def test_signals_install_is_idempotent() -> None:
    from dataSyn.control_plane import ShutdownEvent
    from dataSyn.orchestration.signals import install_signal_handlers, reset_for_tests
    reset_for_tests()
    shutdown = ShutdownEvent()
    s1 = install_signal_handlers(shutdown=shutdown)
    s2 = install_signal_handlers(shutdown=shutdown)
    # Second call returns the already-installed list without re-installing.
    assert s1 == s2
    # SIGINT is always present.
    import signal as _sig
    assert _sig.SIGINT in s1


def test_signals_install_with_extra_signals() -> None:
    import signal as _sig
    from dataSyn.control_plane import ShutdownEvent
    from dataSyn.orchestration.signals import install_signal_handlers, reset_for_tests
    reset_for_tests()
    shutdown = ShutdownEvent()
    extra = [_sig.SIGBREAK] if hasattr(_sig, "SIGBREAK") else []
    s = install_signal_handlers(shutdown=shutdown, extra_signals=extra)
    # The always-installed set is returned; extras may or may not be
    # installable on this platform. Just confirm SIGINT is in s.
    assert _sig.SIGINT in s


def test_signals_reset_for_tests() -> None:
    from dataSyn.orchestration.signals import reset_for_tests
    # Idempotent: just confirm it returns without error.
    reset_for_tests()
    reset_for_tests()


# ---------------------------------------------------------------------------
# orchestration.checkpoints
# ---------------------------------------------------------------------------


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    from dataSyn.orchestration.checkpoints import Checkpoint, LocalCheckpoint
    lc = LocalCheckpoint(tmp_path / "ckpt.json")
    ckpt = Checkpoint(worker_id="w1", current_batch="b-1", within_batch_index=5, records_done_total=10)
    lc.save(ckpt)
    loaded = lc.load("w1")
    assert loaded.worker_id == "w1"
    assert loaded.current_batch == "b-1"
    assert loaded.within_batch_index == 5
    assert loaded.records_done_total == 10


def test_checkpoint_load_missing_file_returns_fresh(tmp_path: Path) -> None:
    from dataSyn.orchestration.checkpoints import Checkpoint, LocalCheckpoint
    lc = LocalCheckpoint(tmp_path / "missing.json")
    ckpt = lc.load("w-new")
    assert isinstance(ckpt, Checkpoint)
    assert ckpt.worker_id == "w-new"
    assert ckpt.records_done_total == 0


def test_checkpoint_load_wrong_worker_returns_fresh(tmp_path: Path) -> None:
    from dataSyn.orchestration.checkpoints import LocalCheckpoint
    lc = LocalCheckpoint(tmp_path / "ckpt.json")
    lc.save_str = lambda x: None  # type: ignore[attr-defined]
    # Save a checkpoint for w1, then load for w2.
    from dataSyn.orchestration.checkpoints import Checkpoint
    lc.save(Checkpoint(worker_id="w1", current_batch="b-1"))
    fresh = lc.load("w2")
    assert fresh.worker_id == "w2"
    assert fresh.current_batch == ""


def test_checkpoint_load_corrupt_json_returns_fresh(tmp_path: Path) -> None:
    from dataSyn.orchestration.checkpoints import LocalCheckpoint
    lc = LocalCheckpoint(tmp_path / "ckpt.json")
    lc._path.write_text("not json", encoding="utf-8")
    fresh = lc.load("w1")
    assert fresh.worker_id == "w1"
    assert fresh.current_batch == ""


def test_checkpoint_clear(tmp_path: Path) -> None:
    from dataSyn.orchestration.checkpoints import Checkpoint, LocalCheckpoint
    lc = LocalCheckpoint(tmp_path / "ckpt.json")
    lc.save(Checkpoint(worker_id="w1"))
    assert lc._path.exists()
    lc.clear()
    assert not lc._path.exists()


# ---------------------------------------------------------------------------
# pipeline.verifier
# ---------------------------------------------------------------------------


def test_pipeline_verifier_passes_clean_record() -> None:
    from dataSyn.pipeline.verifier import verify
    cand = {"answer": "this is a clean answer with no problems", "license": {"spdx_id": "mit"}}
    assert verify(cand) == []


def test_pipeline_verifier_flags_short_answer() -> None:
    from dataSyn.pipeline.verifier import verify
    cand = {"answer": "too short"}
    reasons = verify(cand, min_answer_chars=20)
    assert any("too short" in r for r in reasons)


def test_pipeline_verifier_flags_non_string_answer() -> None:
    from dataSyn.pipeline.verifier import verify
    cand = {"answer": 12345}
    reasons = verify(cand)
    assert any("not a string" in r for r in reasons)


def test_pipeline_verifier_flags_placeholders() -> None:
    from dataSyn.pipeline.verifier import verify
    for bad in ["... TODO later", "lorem <|special|> ipsum"]:
        reasons = verify({"answer": bad})
        assert any("placeholder" in r for r in reasons), f"missed placeholder: {bad!r}"


def test_pipeline_verifier_flags_repeating_ngram() -> None:
    from dataSyn.pipeline.verifier import verify
    # Construct an answer with a clearly repeating trigram.
    answer = "alpha beta gamma " * 10
    reasons = verify({"answer": answer}, max_repeat_ngram=3)
    assert any("repeating" in r for r in reasons)


def test_pipeline_verifier_flags_license_violation() -> None:
    from dataSyn.pipeline.verifier import verify
    cand = {"answer": "ok answer " * 20, "license": {"spdx_id": "gpl-3.0"}}
    reasons = verify(cand, license_allowlist=["mit", "apache-2.0"])
    assert any("allowlist" in r for r in reasons)


# ---------------------------------------------------------------------------
# pipeline.answer + pipeline.critique (FAKE mode)
# ---------------------------------------------------------------------------


def test_pipeline_answer_with_fake_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASYN_FAKE_INFERENCE", "1")
    from dataSyn.pipeline.answer import answer_with_models
    answers = answer_with_models(
        prompt="What is 2+2?",
        model_ids=["a", "b"],
        seed=42,
    )
    assert len(answers) == 2
    for ans in answers:
        assert ans["model_id"] in {"a", "b"}
        assert "id" in ans
        assert "provenance" in ans
        assert "answer" in ans


def test_pipeline_answer_rejects_empty_models() -> None:
    from dataSyn.errors import FatalError
    from dataSyn.pipeline.answer import answer_with_models
    with pytest.raises(FatalError):
        answer_with_models(prompt="x", model_ids=[])


def test_pipeline_critique_with_fake_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASYN_FAKE_INFERENCE", "1")
    from dataSyn.pipeline.critique import critique_answers
    answers = [
        {"id": "r1", "model_id": "a", "answer": "alpha", "provenance": {"batch_id": "b1"}},
        {"id": "r2", "model_id": "b", "answer": "beta", "provenance": {"batch_id": "b1"}},
    ]
    out = critique_answers("Q?", answers, critic_id="critic", seed=1)
    assert len(out) == 2
    for c in out:
        assert c["verdict"] in {"keep", "revise", "drop"}


# ---------------------------------------------------------------------------
# pipeline.orchestrator (FAKE mode)
# ---------------------------------------------------------------------------


def test_pipeline_orchestrator_filters_drop_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASYN_FAKE_INFERENCE", "1")
    from dataSyn.pipeline import orchestrator
    # Patch the two pipeline steps so we don't need real models.
    from dataSyn.pipeline.critique import _fake_critique

    def fake_answer_with_models(prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "id": "a1",
                "model_id": "m1",
                "answer": "good answer that passes the verifier easily " * 2,
                "provenance": {"batch_id": "b1", "manifest_revision": 1, "created_at": "now"},
            },
        ]

    def fake_critique_answers(question: str, answers: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        # Return drop verdict so the record is filtered.
        return [{"strengths": [], "weaknesses": ["bad"], "verdict": "drop", "id": a["id"]} for a in answers]

    monkeypatch.setattr(orchestrator, "answer_with_models", fake_answer_with_models)
    monkeypatch.setattr(orchestrator, "critique_answers", fake_critique_answers)
    out = orchestrator.orchestrate(
        "What?",
        answer_models=["m1"],
        critic_model="critic",
    )
    assert out == []


def test_pipeline_orchestrator_emits_record_for_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASYN_FAKE_INFERENCE", "1")
    from dataSyn.pipeline import orchestrator

    def fake_answer_with_models(prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [{
            "id": "a1",
            "model_id": "m1",
            "answer": "This is a thoughtful answer that explains the question carefully and provides good context for the reader.",
            "provenance": {"batch_id": "b1", "manifest_revision": 1, "created_at": "now"},
        }]

    def fake_critique_answers(question: str, answers: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        return [{"strengths": ["clear"], "weaknesses": [], "verdict": "keep", "id": a["id"]} for a in answers]

    monkeypatch.setattr(orchestrator, "answer_with_models", fake_answer_with_models)
    monkeypatch.setattr(orchestrator, "critique_answers", fake_critique_answers)
    out = orchestrator.orchestrate("Q?", answer_models=["m1"], critic_model="critic")
    assert len(out) == 1
    rec = out[0]
    assert rec["question"] == "Q?"
    assert rec["license"]["spdx_id"] == "apache-2.0"


def test_pipeline_orchestrator_rejects_empty_inputs() -> None:
    from dataSyn.errors import FatalError
    from dataSyn.pipeline import orchestrator
    with pytest.raises(FatalError):
        orchestrator.orchestrate("", answer_models=["m1"], critic_model="c")
    with pytest.raises(FatalError):
        orchestrator.orchestrate("Q?", answer_models=[], critic_model="c")


# ---------------------------------------------------------------------------
# release.pipeline
# ---------------------------------------------------------------------------


def test_release_pipeline_dataset_sha(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.release.pipeline import _dataset_sha
    s = FakeStorage()
    s.put("records/r1.json", b'{"id":"r1"}')
    s.put("records/r2.json", b'{"id":"r2"}')
    h1 = _dataset_sha(s)
    h2 = _dataset_sha(s)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex


def test_release_pipeline_dataset_sha_changes_with_data(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.release.pipeline import _dataset_sha
    s = FakeStorage()
    s.put("records/r1.json", b'{"id":"r1"}')
    h1 = _dataset_sha(s)
    s.put("records/r1.json", b'{"id":"r1-changed"}')
    h2 = _dataset_sha(s)
    assert h1 != h2


def test_release_pipeline_sbom_fallback(tmp_path: Path) -> None:
    """When syft is not installed, _write_sbom writes a minimal stub."""
    from dataSyn.release.pipeline import _write_sbom
    out_dir = tmp_path / "release"
    out_dir.mkdir()
    result = _write_sbom(str(out_dir))
    # Returns None on fallback (no syft in the dev env).
    assert result is None
    sbom = out_dir / "sbom.cdx.json"
    assert sbom.exists()
    import json as _json
    data = _json.loads(sbom.read_text(encoding="utf-8"))
    assert data["bomFormat"] == "CycloneDX"


def test_release_pipeline_regenerate_licenses(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.release.pipeline import _regenerate_licenses
    s = FakeStorage()
    s.put("records/r1.json", b'{"id":"r1","license":{"spdx_id":"mit"}}')
    s.put("records/r2.json", b'{"id":"r2","license":{"spdx_id":"apache-2.0"}}')
    s.put("records/r3.json", b'{"id":"r3","license":{"spdx_id":"mit"}}')
    out = tmp_path / "LICENSES.md"
    _regenerate_licenses(s, output_path=str(out))
    text = out.read_text(encoding="utf-8")
    assert "mit" in text.lower()
    assert "apache-2.0" in text.lower()


# ---------------------------------------------------------------------------
# dedup.embed (fake)
# ---------------------------------------------------------------------------


def test_dedup_embed_fake_normalized() -> None:
    from dataSyn.dedup.embed import _fake_embed
    import math
    v = _fake_embed("the quick brown fox", dim=64)
    assert len(v) == 64
    norm = math.sqrt(sum(x * x for x in v))
    assert abs(norm - 1.0) < 1e-9


def test_dedup_embed_fake_empty_text() -> None:
    from dataSyn.dedup.embed import _fake_embed
    assert _fake_embed("", dim=16) == [0.0] * 16


def test_dedup_embed_fake_deterministic() -> None:
    from dataSyn.dedup.embed import _fake_embed
    a = _fake_embed("hello world", dim=32)
    b = _fake_embed("hello world", dim=32)
    assert a == b


# ---------------------------------------------------------------------------
# dedup.faiss_index (fake mode)
# ---------------------------------------------------------------------------


def test_faiss_index_rejects_zero_dim() -> None:
    from dataSyn.dedup.faiss_index import FaissIndex
    with pytest.raises(ValueError):
        FaissIndex(dim=0, fake=True)


def test_faiss_index_add_and_search_fake() -> None:
    from dataSyn.dedup.faiss_index import FaissIndex
    from dataSyn.models_schemas import Embedding
    import math
    idx = FaissIndex(dim=16, fake=True)
    # Use record ids that shard to the same bucket (same 2-hex prefix "00")
    # so the search query and the stored vector can see each other.
    v1 = [1.0, 0.0] + [0.0] * 14
    v2 = [0.0, 1.0] + [0.0] * 14
    e1 = Embedding(vector=v1, model_id="test", dim=16, l2_norm=math.sqrt(sum(x * x for x in v1)))
    e2 = Embedding(vector=v2, model_id="test", dim=16, l2_norm=math.sqrt(sum(x * x for x in v2)))
    idx.add("r_00aa", e1)
    idx.add("r_00bb", e2)
    hits = idx.search(e1, k=5)
    assert len(hits) >= 1
    # The first hit should be r_00aa (identity).
    assert hits[0][0] == "r_00aa"
    assert hits[0][1] > 0.99


def test_faiss_index_dim_mismatch_raises() -> None:
    from dataSyn.dedup.faiss_index import FaissIndex
    from dataSyn.models_schemas import Embedding
    import math
    idx = FaissIndex(dim=16, fake=True)
    v = [0.0] * 8
    e = Embedding(vector=v, model_id="x", dim=8, l2_norm=math.sqrt(sum(x * x for x in v)))
    with pytest.raises(ValueError):
        idx.add("r_00aa", e)
    with pytest.raises(ValueError):
        idx.search(e)


def test_faiss_index_eviction() -> None:
    from dataSyn.dedup.faiss_index import FaissIndex
    from dataSyn.models_schemas import Embedding
    import math
    idx = FaissIndex(dim=8, max_active_shards=2, fake=True)
    v = [0.0] * 8
    # Force-add into 5 different shards.
    for i in range(5):
        # The shard is determined by the 2-hex prefix of the suffix.
        rid = f"r_{i:02x}{'0' * 16}"
        emb = Embedding(vector=v, model_id="x", dim=8, l2_norm=math.sqrt(sum(x * x for x in v)))
        idx.add(rid, emb)
    # LRU eviction should have left only 2 shards.
    assert len(idx._shards) <= 2


def test_faiss_index_search_empty_shard() -> None:
    from dataSyn.dedup.faiss_index import FaissIndex
    from dataSyn.models_schemas import Embedding
    import math
    idx = FaissIndex(dim=8, fake=True)
    v = [0.0] * 8
    e = Embedding(vector=v, model_id="x", dim=8, l2_norm=math.sqrt(sum(x * x for x in v)))
    assert idx.search(e) == []


# ---------------------------------------------------------------------------
# dedup.run (fake mode)
# ---------------------------------------------------------------------------


def test_dedup_run_empty_storage(tmp_path: Path) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.dedup.run import run_dedup
    s = FakeStorage()
    rep = run_dedup(s, fake=True)
    assert rep.clusters == 0
    assert rep.duplicates == 0


def test_dedup_run_deduplicates_identical_records(tmp_path: Path) -> None:
    import json as _json
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.dedup.run import run_dedup
    s = FakeStorage()
    # Use the same 2-hex shard prefix so both records hit the same FAISS
    # shard and the search can find a nearest neighbor.
    text = "this is a long answer that should dedupe with itself"
    rec1 = {"id": "r_00aa", "answer": text, "l3_score": 0.7}
    rec2 = {"id": "r_00bb", "answer": text, "l3_score": 0.5}
    s.put("records/r_00aa.json", _json.dumps(rec1).encode("utf-8"))
    s.put("records/r_00bb.json", _json.dumps(rec2).encode("utf-8"))
    rep = run_dedup(s, fake=True, threshold=0.5)
    # At least one duplicate should be detected (the two identical texts).
    assert rep.duplicates >= 1


def test_dedup_run_cluster_cap_min_floor_drops_low_l3(tmp_path: Path) -> None:
    """When a cluster has >= cluster_cap_min_floor members, the lowest-L3
    members should be dropped for the cap."""
    import json as _json
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.dedup.run import run_dedup
    s = FakeStorage()
    text = "the same exact answer text used by all members of this cluster"
    # 3 members in the same shard; floor=2 means the lowest-L3 is dropped.
    s.put("records/r_00a1.json", _json.dumps({"id": "r_00a1", "answer": text, "l3_score": 0.9}).encode("utf-8"))
    s.put("records/r_00a2.json", _json.dumps({"id": "r_00a2", "answer": text, "l3_score": 0.7}).encode("utf-8"))
    s.put("records/r_00a3.json", _json.dumps({"id": "r_00a3", "answer": text, "l3_score": 0.3}).encode("utf-8"))
    rep = run_dedup(s, fake=True, threshold=0.5, cluster_cap_min_floor=2)
    assert rep.duplicates >= 1
    assert rep.dropped_for_cap >= 1


def test_dedup_run_skips_records_missing_id_or_answer(tmp_path: Path) -> None:
    """Records without an id or answer field are skipped, not crashed on."""
    import json as _json
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.dedup.run import run_dedup
    s = FakeStorage()
    # no id
    s.put("records/r_aaaa.json", _json.dumps({"answer": "x"}).encode("utf-8"))
    # no answer / output / final_answer
    s.put("records/r_bbbb.json", _json.dumps({"id": "r_bbbb"}).encode("utf-8"))
    # garbage JSON
    s.put("records/r_cccc.json", b"not json {")
    # non-bytes-clean: actually storage stores raw bytes, this is fine
    rep = run_dedup(s, fake=True)
    assert rep.clusters == 0
    assert rep.duplicates == 0


def test_dedup_run_skips_records_without_answer(tmp_path: Path) -> None:
    import json as _json
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.dedup.run import run_dedup
    s = FakeStorage()
    s.put("records/r1.json", _json.dumps({"id": "r_aaaa"}).encode("utf-8"))
    rep = run_dedup(s, fake=True)
    assert rep.clusters == 0

# ---------------------------------------------------------------------------
# agent.memory
# ---------------------------------------------------------------------------


def test_agent_memory_round_trip(tmp_path: Path) -> None:
    from dataSyn.agent.memory import AgentMemory, MemoryConfig
    cfg = MemoryConfig(root=str(tmp_path), token_budget=8000, summarize_every=8)
    mem = AgentMemory("run_test_xyz", cfg=cfg)
    mem.append(0, "user", "hello")
    mem.append(1, "planner", "thinking...", tool_call={"name": "x", "args": {}})
    mem.append(2, "tool", "out")
    assert mem.tokens_used() >= 0
    items = list(mem.iter())
    assert len(items) == 3
    assert items[0].role == "user"
    assert items[1].tool_call is not None
    mem.clear()
    # After clear, iter() yields nothing because the file is gone.
    assert list(mem.iter()) == []


def test_agent_memory_iter_skips_garbage_lines(tmp_path: Path) -> None:
    from dataSyn.agent.memory import AgentMemory, MemoryConfig
    cfg = MemoryConfig(root=str(tmp_path))
    mem = AgentMemory("run_garbage", cfg=cfg)
    mem.append(0, "user", "valid")
    # Append a garbage line directly
    with open(mem.path, "a", encoding="utf-8") as f:
        f.write("not json at all\n")
    items = list(mem.iter())
    assert len(items) == 1
    assert items[0].content == "valid"


# ---------------------------------------------------------------------------
# agent.planner
# ---------------------------------------------------------------------------


def test_agent_planner_step_budget_exhausted() -> None:
    from dataSyn.agent.planner import plan
    from dataSyn.models_schemas import RunBudget
    b = RunBudget(max_steps=3)
    out = plan("anything", [], [], planner="default", budget=b, step=10)
    assert "final_answer" in out
    assert "budget" in out["final_answer"].lower()


def test_agent_planner_parse_react_extracts_json() -> None:
    from dataSyn.agent.planner import _parse_react
    out = _parse_react('some text {"thought": "hi", "final_answer": "done"} trailing')
    assert out["thought"] == "hi"
    assert out["final_answer"] == "done"


def test_agent_planner_parse_react_rejects_non_json() -> None:
    from dataSyn.agent.planner import _parse_react
    with pytest.raises(ValueError):
        _parse_react("no json in this string at all")


def test_agent_planner_format_history_empty() -> None:
    from dataSyn.agent.planner import _format_history, _format_tools
    assert "(no history yet)" in _format_history([])
    assert "(no tools available)" in _format_tools([])


def test_agent_planner_format_tools_and_history() -> None:
    from dataSyn.agent.planner import _format_history, _format_tools
    tools = [{"name": "shell", "description": "run cmd", "args": {"cmd": "list[str]"}}]
    s = _format_tools(tools)
    assert "shell" in s and "run cmd" in s and "cmd" in s
    history = [{"thought": "t1", "action": {"name": "shell", "args": {"cmd": ["echo"]}}, "observation": "ok"}]
    h = _format_history(history)
    assert "Step 0" in h and "shell" in h and "ok" in h


# ---------------------------------------------------------------------------
# agent.verifier
# ---------------------------------------------------------------------------


def test_agent_verifier_empty_claim_raises() -> None:
    from dataSyn.agent.verifier import verify
    from dataSyn.errors import FatalError
    with pytest.raises(FatalError):
        verify("", "evidence", verifier="default")


def test_agent_verifier_parse_extracts_json() -> None:
    from dataSyn.agent.verifier import _parse
    raw = _parse('{"supported": true, "confidence": 0.5, "reason": "ok"}')
    assert raw["supported"] is True
    assert raw["confidence"] == 0.5


def test_agent_verifier_parse_rejects_non_json() -> None:
    from dataSyn.agent.verifier import _parse
    with pytest.raises(ValueError):
        _parse("no json in this string at all")

# ---------------------------------------------------------------------------
# agent.runtime
# ---------------------------------------------------------------------------


def test_agent_runtime_empty_goal_raises() -> None:
    from dataSyn.agent.runtime import run_react_loop
    from dataSyn.errors import FatalError
    with pytest.raises(FatalError):
        run_react_loop("", planner="default")


def test_agent_runtime_final_answer_short_circuits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.agent.memory import MemoryConfig
    from dataSyn.agent.runtime import run_react_loop
    # Stub plan() to return a final_answer immediately, avoiding torch.
    def _stub_plan(goal, tools, history, *, planner, budget, step, seed):  # type: ignore[no-untyped-def]
        return {"thought": "all done", "final_answer": "42"}
    # runtime.py does `from dataSyn.agent.planner import plan`, so we must
    # patch the imported binding, not the planner module's attribute.
    monkeypatch.setattr("dataSyn.agent.runtime.plan", _stub_plan)
    res = run_react_loop(
        "what is the answer?",
        planner="ignored",
        tool_registry=None,
        budget=None,
        memory_cfg=MemoryConfig(root=str(tmp_path)),
    )
    assert res.final_answer == "42"
    assert res.steps == 1
    assert res.finished_reason == "ok"


def test_agent_runtime_steps_exhausted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.agent.memory import MemoryConfig
    from dataSyn.agent.runtime import run_react_loop
    from dataSyn.models_schemas import RunBudget

    def _stub_plan(goal, tools, history, *, planner, budget, step, seed):  # type: ignore[no-untyped-def]
        return {"thought": "still going", "action": {"name": "shell", "args": {"cmd": ["echo", "x"]}}}

    monkeypatch.setattr("dataSyn.agent.runtime.plan", _stub_plan)
    from dataSyn.agent.tools.registry import ToolRegistry, Tool
    reg = ToolRegistry()
    reg.register(Tool(name="shell", description="no-op", runner=lambda _args: "ok", enabled=True))
    res = run_react_loop(
        "do something",
        planner="ignored",
        tool_registry=reg,
        budget=RunBudget(max_steps=2, max_wallclock_s=60, max_cost_usd=1.0, max_tokens=1_000_000),
        memory_cfg=MemoryConfig(root=str(tmp_path)),
    )
    assert res.steps == 2
    assert res.finished_reason == "budget"

# ---------------------------------------------------------------------------
# agent.tools
# ---------------------------------------------------------------------------


def test_agent_tools_tool_disabled_by_default() -> None:
    from dataSyn.agent.tools import Tool
    t = Tool(name="x", description="d", runner=lambda a: "ran")
    assert t.enabled is False
    out = t.run({"any": 1})
    assert "disabled" in out


def test_agent_tools_tool_runs_when_enabled() -> None:
    from dataSyn.agent.tools import Tool
    t = Tool(name="x", description="d", runner=lambda a: f"ok:{a.get("q")}", enabled=True)
    assert t.run({"q": "hi"}) == "ok:hi"


# ---------------------------------------------------------------------------
# agent.tools.registry
# ---------------------------------------------------------------------------


def test_agent_toolregistry_register_get_iter(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry, Tool
    r = ToolRegistry()
    t = Tool(name="dummy", description="d", enabled=True)
    r.register(t)
    assert r.get("dummy") is t
    assert r.get("missing") is None
    assert [x.name for x in r] == ["dummy"]
    assert [x.name for x in r.all()] == ["dummy"]


def test_agent_toolregistry_default_registers_known_tools(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    r = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb"), enable_shell=False, enable_python=True)
    names = {t.name for t in r.all()}
    for must in ("shell", "python", "files", "http", "github", "search"):
        assert must in names, f"missing tool: {must}"


# ---------------------------------------------------------------------------
# agent.api  (build_app requires fastapi; we import-skip if not present)
# ---------------------------------------------------------------------------


def test_agent_api_build_app_skipped_if_no_fastapi() -> None:
    pytest.importorskip("fastapi", reason="fastapi not installed")
    from dataSyn.agent.api import build_app
    app = build_app(require_auth=False)
    assert app is not None
    paths = {r.path for r in app.routes}  # type: ignore[attr-defined]
    assert "/healthz" in paths

# ---------------------------------------------------------------------------
# train.sft
# ---------------------------------------------------------------------------


def test_train_sft_default_lora_dump_is_valid() -> None:
    from dataSyn.train.sft import DEFAULT_LORA
    assert DEFAULT_LORA.r == 16
    assert DEFAULT_LORA.alpha == 32
    assert "q" in DEFAULT_LORA.target_modules
    assert DEFAULT_LORA.task_type == "CAUSAL_LM"


def test_train_sft_fake_mode_writes_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.train import sft as sft_mod
    from dataSyn.train.sft import train_sft
    # Force the fake path even if a prior test or env var set it off.
    monkeypatch.setattr(sft_mod, "_FAKE", True)
    out = train_sft(
        [{"question": "q1", "answer": "a1"}, {"question": "q2", "answer": "a2"}],
        base_model="dummy/base",
        output_dir=str(tmp_path / "out"),
    )
    assert (tmp_path / "out" / "train_config.json").exists()
    assert (tmp_path / "out" / "adapter").is_dir()
    assert (tmp_path / "out" / "adapter" / "adapter_model.fake").exists()
    assert len(out["adapter_sha"]) == 64
    assert len(out["data_sha"]) == 64


def test_train_sft_real_mode_raises_when_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    orig_import = builtins.__import__
    def _no_torch(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "torch":
            raise ImportError("blocked")
        return orig_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", _no_torch)
    from dataSyn.train import sft as sft_mod
    from dataSyn.train.sft import train_sft
    from dataSyn.errors import FatalError
    monkeypatch.setattr(sft_mod, "_FAKE", False)
    with pytest.raises(FatalError):
        train_sft([{"question": "q", "answer": "a"}], base_model="x", output_dir="out_does_not_matter")

# ---------------------------------------------------------------------------
# train.dpo
# ---------------------------------------------------------------------------


def test_train_dpo_fake_mode_writes_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.train import dpo as dpo_mod
    from dataSyn.train.dpo import train_dpo
    from dataSyn.models_schemas import DPOPair
    monkeypatch.setattr(dpo_mod, "_FAKE", True)
    pairs = [DPOPair(record_id="r_00aaaa", chosen="c", rejected="r", l3_score_chosen=0.7, l3_score_rejected=0.3)]
    out = train_dpo(pairs, base_model="dummy", output_dir=str(tmp_path / "out"))
    assert (tmp_path / "out" / "train_config.json").exists()
    assert len(out["data_sha"]) == 64


def test_train_dpo_real_mode_raises_when_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    orig_import = builtins.__import__
    def _no_torch(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "torch":
            raise ImportError("blocked")
        return orig_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", _no_torch)
    from dataSyn.train import dpo as dpo_mod
    from dataSyn.train.dpo import train_dpo
    from dataSyn.errors import FatalError
    # Force the real path even if DATASYN_FAKE_TRAIN is set in the env.
    monkeypatch.setattr(dpo_mod, "_FAKE", False)
    with pytest.raises(FatalError):
        train_dpo([], base_model="x", output_dir="out")


# ---------------------------------------------------------------------------
# train.merge
# ---------------------------------------------------------------------------


def test_train_merge_rejects_unknown_format() -> None:
    from dataSyn.train.merge import merge
    with pytest.raises(ValueError):
        merge("adapter", "base", output_path="out", fmt="nonsense")


def test_train_merge_real_mode_raises_when_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    orig_import = builtins.__import__
    def _no_torch(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name == "torch":
            raise ImportError("blocked")
        return orig_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", _no_torch)
    from dataSyn.train.merge import merge
    from dataSyn.errors import FatalError
    with pytest.raises(FatalError):
        merge("adapter", "base", output_path="out", fmt="fp16")


# ---------------------------------------------------------------------------
# train.eval
# ---------------------------------------------------------------------------


def test_train_eval_falls_back_to_construct_when_config_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.train.eval import evaluate
    from pathlib import Path as _P
    def _stub_benchmarks(model, *, benchmarks, output_dir):  # type: ignore[no-untyped-def]
        _P(output_dir).mkdir(parents=True, exist_ok=True)
        return {b: 0.5 for b in benchmarks}
    monkeypatch.setattr("dataSyn.train.eval.run_benchmarks", _stub_benchmarks)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "train_config.json").write_text("{}", encoding="utf-8")
    card = evaluate(str(adapter), "base", version="v0.1.0", output_dir=str(adapter))
    assert card.version == "v0.1.0"
    assert card.ok_to_release is False
    assert isinstance(card.adapter_sha, str) and len(card.adapter_sha) == 64

# ---------------------------------------------------------------------------
# release.pipeline  (run_release end-to-end with fakes)
# ---------------------------------------------------------------------------


def test_release_run_release_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.release import pipeline as rp
    import json as _json
    s = FakeStorage()
    s.put("records/r1.json", _json.dumps({"id": "r1", "answer": "hello"}).encode("utf-8"))
    s.put("records/r2.json", _json.dumps({"id": "r2", "answer": "world"}).encode("utf-8"))
    from dataSyn.models_schemas import GateVerdict
    def _stub_run_gate(storage, *, version):  # type: ignore[no-untyped-def]
        return GateVerdict(
            version=version,
            ok=True,
            checks=[],
            blockers=[],
            decided_at="2026-06-20T00:00:00+00:00",
        )
    monkeypatch.setattr(rp, "run_gate", _stub_run_gate)
    out = rp.run_release(s, version="v0.1.0", output_root=str(tmp_path / "release"))
    assert (Path(out) / "MANIFEST.json").exists()
    manifest = _json.loads((Path(out) / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "v0.1.0"
    assert manifest["ok"] is True
    assert len(manifest["dataset_sha256"]) == 64


def test_release_run_release_dataset_sha_changes_with_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.storage.fake import FakeStorage
    from dataSyn.release import pipeline as rp
    import json as _json
    from dataSyn.models_schemas import GateVerdict
    def _stub_run_gate(storage, *, version):  # type: ignore[no-untyped-def]
        return GateVerdict(version=version, ok=True, checks=[], blockers=[], decided_at="2026-06-20T00:00:00+00:00")
    monkeypatch.setattr(rp, "run_gate", _stub_run_gate)
    s1 = FakeStorage()
    s1.put("records/r1.json", _json.dumps({"id": "r1", "answer": "a"}).encode("utf-8"))
    out1 = rp.run_release(s1, version="v0.1.0", output_root=str(tmp_path / "r1"))
    m1 = _json.loads((Path(out1) / "MANIFEST.json").read_text(encoding="utf-8"))
    s2 = FakeStorage()
    s2.put("records/r1.json", _json.dumps({"id": "r1", "answer": "b"}).encode("utf-8"))
    out2 = rp.run_release(s2, version="v0.1.1", output_root=str(tmp_path / "r2"))
    m2 = _json.loads((Path(out2) / "MANIFEST.json").read_text(encoding="utf-8"))
    assert m1["dataset_sha256"] != m2["dataset_sha256"]


# ---------------------------------------------------------------------------
# agent.tools.registry  (in-process tool smoke tests)
# ---------------------------------------------------------------------------


def test_python_tool_subprocess_fallback_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    # Stub _subprocess_run so the test does not actually fork a process; that
    # way the test is stable on Windows under pytest capture as well as POSIX.
    from dataSyn.agent.tools import registry as reg_mod
    def _fake_subprocess(cmd, *, cwd, timeout_s, env=None, mem_bytes=None, cpu_s=None):  # type: ignore[no-untyped-def]
        return (0, "hello from python tool\n", "")
    monkeypatch.setattr(reg_mod, "_subprocess_run", _fake_subprocess)
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb"), enable_python=True)
    py = reg.get("python")
    assert py is not None
    out = py.run({"code": "print('hello from python tool')"})
    assert "hello from python tool" in out
    sh = reg.get("shell")
    assert sh is not None
    out_disabled = sh.run({"cmd": ["echo", "hi"]})
    assert "disabled" in out_disabled


def test_python_tool_rejects_too_long_code(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb2"), enable_python=True)
    py = reg.get("python")
    assert py is not None
    big = "\n".join(["x = 1"] * 250)
    out = py.run({"code": big})
    assert "exceeds 200 lines" in out or "subprocess fallback" in out


def test_python_tool_rejects_non_string_code(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb3"), enable_python=True)
    py = reg.get("python")
    assert py is not None
    out = py.run({"code": 12345})  # type: ignore[dict-item]
    assert "must be a non-empty string" in out


def test_files_tool_round_trip(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb4"), enable_python=False)
    f = reg.get("files")
    assert f is not None
    assert f.enabled is True
    assert "wrote 5 bytes" in f.run({"op": "write", "path": "x.txt", "content": "hello"})
    assert f.run({"op": "read", "path": "x.txt"}) == "hello"
    assert f.run({"op": "list", "path": "."}).strip() == "x.txt"


def test_files_tool_blocks_traversal(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb5"), enable_python=False)
    f = reg.get("files")
    assert f is not None
    out = f.run({"op": "read", "path": "../etc/passwd"})
    # Either branch of the path-safety guard is acceptable: absolute-path
    # rejection or ".." segment detection. Both indicate traversal was blocked.
    assert "sandbox" in out or "traversal" in out


def test_http_tool_rejects_non_https(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb6"), enable_python=False)
    h = reg.get("http")
    assert h is not None
    out = h.run({"url": "http://example.com/"})
    assert "only https" in out


def test_github_tool_requires_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    from dataSyn.agent.tools.registry import ToolRegistry, _make_github_tool
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb7"), enable_python=False)
    g = _make_github_tool(enabled=True)
    reg.register(g)
    out = reg.get("github").run({"path": "/repos/foo/bar"})
    assert "GITHUB_TOKEN" in out


def test_search_tool_returns_query(tmp_path: Path) -> None:
    from dataSyn.agent.tools.registry import ToolRegistry, _make_search_tool
    reg = ToolRegistry.default(sandbox_dir=str(tmp_path / "sb8"), enable_python=False)
    # Re-register the search tool enabled; default registry has it disabled.
    reg.register(_make_search_tool(enabled=True))
    s = reg.get("search")
    assert s is not None
    out = s.run({"q": "what is dataSyn?"})
    assert "what is dataSyn?" in out


# ---------------------------------------------------------------------------
# pipeline.dag
# ---------------------------------------------------------------------------


def _step(name: str, *, kind: str = "answer", model_id: str | None = None,
          depends_on: list[str] | None = None, when: str | None = None,
          cacheable: bool = True) -> "PipelineStep":  # type: ignore[name-defined]
    from dataSyn.models_schemas import PipelineStep, PipelineStepKind
    return PipelineStep(
        name=name,
        kind=PipelineStepKind(value=kind),
        model_id=model_id,
        depends_on=list(depends_on or []),
        when=when,
        cacheable=cacheable,
    )


def test_pipeline_dag_topological_order_linear() -> None:
    from dataSyn.pipeline.dag import topological_order
    from dataSyn.models_schemas import Pipeline
    p = Pipeline(
        name="p1", version=1,
        steps=[_step("a"), _step("b", depends_on=["a"]), _step("c", depends_on=["b"])],
    )
    order = [s.name for s in topological_order(p)]
    assert order == ["a", "b", "c"]


def test_pipeline_dag_topological_order_fan_in() -> None:
    from dataSyn.pipeline.dag import topological_order
    from dataSyn.models_schemas import Pipeline
    p = Pipeline(
        name="p2", version=1,
        steps=[_step("a"), _step("b"), _step("c", depends_on=["a", "b"])],
    )
    order = [s.name for s in topological_order(p)]
    # a and b may be in any order, but both must precede c
    assert order[-1] == "c"
    assert set(order[:2]) == {"a", "b"}


def test_pipeline_dag_topological_order_parallel_groups() -> None:
    from dataSyn.pipeline.dag import plan_steps
    from dataSyn.models_schemas import Pipeline
    p = Pipeline(
        name="p3", version=1,
        steps=[_step("a"), _step("b"), _step("c", depends_on=["a", "b"])],
    )
    plan = plan_steps(p)
    by_name = {ps.name: ps for ps in plan}
    assert by_name["a"].parallel_group == 0
    assert by_name["b"].parallel_group == 0
    assert by_name["c"].parallel_group == 1


def test_pipeline_dag_cycle_detected() -> None:
    from dataSyn.pipeline.dag import topological_order
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import FatalError
    p = Pipeline(
        name="cyc", version=1,
        steps=[_step("a", depends_on=["b"]), _step("b", depends_on=["a"])],
    )
    with pytest.raises(FatalError) as exc:
        topological_order(p)
    assert "cycle" in str(exc.value).lower()


def test_pipeline_dag_unknown_dep_detected() -> None:
    from dataSyn.pipeline.dag import _validate_dag
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import FatalError
    p = Pipeline(name="unk", version=1, steps=[_step("a", depends_on=["zzz"])])
    with pytest.raises(FatalError) as exc:
        _validate_dag(p)
    assert "unknown" in str(exc.value).lower()


def test_pipeline_dag_duplicate_step_names_detected() -> None:
    from dataSyn.pipeline.dag import _validate_dag
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import FatalError
    p = Pipeline(name="dup", version=1, steps=[_step("a"), _step("a")])
    with pytest.raises(FatalError) as exc:
        _validate_dag(p)
    assert "duplicate" in str(exc.value).lower()


def test_pipeline_dag_self_edge_detected() -> None:
    from dataSyn.pipeline.dag import _validate_dag
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import FatalError
    p = Pipeline(name="self", version=1, steps=[_step("a", depends_on=["a"])])
    with pytest.raises(FatalError) as exc:
        _validate_dag(p)
    assert "itself" in str(exc.value).lower()


def test_pipeline_dag_dry_run_report() -> None:
    from dataSyn.pipeline.dag import run_dry_run
    from dataSyn.models_schemas import Pipeline
    p = Pipeline(
        name="dr", version=2,
        steps=[
            _step("a"),
            _step("b", depends_on=["a"]),
            _step("c", depends_on=["a"], kind="audit", when="a.ok", cacheable=False),
        ],
    )
    rep = run_dry_run(p, cache_root="/tmp/cache_test")
    assert rep.pipeline_name == "dr"
    assert rep.pipeline_version == 2
    assert rep.step_count == 3
    assert rep.cache_root == "/tmp/cache_test"
    assert rep.cacheable_count == 2  # a, b; c is cacheable=False
    assert rep.conditional_count == 1
    d = rep.to_dict()
    assert d["pipeline"] == "dr"
    assert d["cacheable_count"] == 2
    # The conditional step c lives in parallel_group 1 (after a); b also at 1.
    assert set(rep.parallel_groups[1]) == {"b", "c"}


def test_pipeline_dag_step_cache_key_deterministic() -> None:
    from dataSyn.pipeline.dag import step_cache_key
    s1 = _step("a", model_id="m1")
    s2 = _step("a", model_id="m1")
    k1 = step_cache_key(s1, {"in": "hello"})
    k2 = step_cache_key(s2, {"in": "hello"})
    assert k1 == k2
    assert len(k1) == 64  # sha256 hex
    # Different input => different key
    k3 = step_cache_key(s1, {"in": "world"})
    assert k1 != k3
    # Different model => different key
    s3 = _step("a", model_id="m2")
    k4 = step_cache_key(s3, {"in": "hello"})
    assert k1 != k4


def test_pipeline_dag_evaluate_when_basic() -> None:
    from dataSyn.pipeline.dag import evaluate_when
    # None or empty is always True
    assert evaluate_when(None, {}) is True
    assert evaluate_when("", {}) is True
    # Equality
    assert evaluate_when("a == 1", {"a": 1}) is True
    assert evaluate_when("a == 2", {"a": 1}) is False
    # Numeric comparison
    assert evaluate_when("score > 0.5", {"score": 0.7}) is True
    assert evaluate_when("score < 0.5", {"score": 0.7}) is False
    # String
    assert evaluate_when("name == \"foo\"", {"name": "foo"}) is True
    # Membership
    assert evaluate_when("x in items", {"x": "b", "items": ["a", "b", "c"]}) is True
    assert evaluate_when("x in items", {"x": "z", "items": ["a", "b", "c"]}) is False
    assert evaluate_when("x not in items", {"x": "z", "items": ["a", "b", "c"]}) is True
    # Boolean logic
    assert evaluate_when("a and b", {"a": True, "b": True}) is True
    assert evaluate_when("a and b", {"a": True, "b": False}) is False
    assert evaluate_when("a or b", {"a": False, "b": True}) is True
    assert evaluate_when("not a", {"a": False}) is True
    # Dotted path
    assert evaluate_when("verifier.confidence > 0.7", {"verifier": {"confidence": 0.9}}) is True
    # List literal
    assert evaluate_when("x in [1, 2, 3]", {"x": 2}) is True


def test_pipeline_dag_evaluate_when_errors() -> None:
    from dataSyn.pipeline.dag import evaluate_when
    from dataSyn.errors import FatalError
    with pytest.raises(FatalError):
        evaluate_when("a + 1", {"a": 1})  # + is not supported
    with pytest.raises(FatalError):
        evaluate_when("a == 1 trailing junk", {"a": 1})
    with pytest.raises(FatalError):
        evaluate_when("unknown_var == 1", {})  # unknown identifier
    with pytest.raises(FatalError):
        evaluate_when("(a == 1", {"a": 1})  # unclosed paren


def test_pipeline_dag_load_pipeline_from_yaml(tmp_path: Path) -> None:
    import yaml as _yaml
    from dataSyn.pipeline.dag import load_pipeline
    raw = {
        "name": "from_yaml",
        "version": 1,
        "steps": [
            {"name": "answer", "kind": "answer", "model_id": "qwen-3b"},
            {"name": "verifier", "kind": "verifier", "model_id": "phi-3.5", "depends_on": ["answer"]},
        ],
    }
    p = tmp_path / "p.yaml"
    p.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_pipeline(p)
    assert loaded.name == "from_yaml"
    assert [s.name for s in loaded.steps] == ["answer", "verifier"]


def test_pipeline_dag_load_pipeline_missing_file(tmp_path: Path) -> None:
    from dataSyn.pipeline.dag import load_pipeline
    from dataSyn.errors import FatalError
    with pytest.raises(FatalError) as exc:
        load_pipeline(tmp_path / "missing.yaml")
    assert "not found" in str(exc.value).lower()


def test_pipeline_dag_load_pipeline_invalid_yaml(tmp_path: Path) -> None:
    from dataSyn.pipeline.dag import load_pipeline
    from dataSyn.errors import FatalError
    p = tmp_path / "bad.yaml"
    p.write_text(": not: [valid", encoding="utf-8")
    with pytest.raises(FatalError):
        load_pipeline(p)


def test_pipeline_dag_load_pipeline_schema_violation(tmp_path: Path) -> None:
    """A step with an unknown kind must fail schema validation."""
    import yaml as _yaml
    from dataSyn.pipeline.dag import load_pipeline
    from dataSyn.errors import FatalError
    raw = {
        "name": "bad",
        "version": 1,
        "steps": [{"name": "x", "kind": "this_kind_does_not_exist"}],
    }
    p = tmp_path / "bad.yaml"
    p.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(FatalError):
        load_pipeline(p)


def test_pipeline_dag_load_pipeline_extra_field_forbidden(tmp_path: Path) -> None:
    """The strict schema rejects unknown fields. Authoring typo must crash."""
    import yaml as _yaml
    from dataSyn.pipeline.dag import load_pipeline
    from dataSyn.errors import FatalError
    raw = {
        "name": "typo",
        "version": 1,
        "steps": [{"name": "answer", "kind": "answer", "bogus_field": "x"}],
    }
    p = tmp_path / "typo.yaml"
    p.write_text(_yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(FatalError):
        load_pipeline(p)


# ---------------------------------------------------------------------------
# pipeline.executor
# ---------------------------------------------------------------------------


def _ex_step(name: str, *, kind: str = "custom", depends_on: list[str] | None = None,
             retry: int = 0, when: str | None = None, cacheable: bool = True) -> "PipelineStep":  # type: ignore[name-defined]
    from dataSyn.models_schemas import PipelineStep, PipelineStepKind
    return PipelineStep(
        name=name, kind=PipelineStepKind(value=kind), model_id=None,
        depends_on=list(depends_on or []), retry=retry, when=when, cacheable=cacheable,
    )


def test_executor_runs_steps_in_topo_order(tmp_path: Path) -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    seen: list[str] = []
    def h(ctx):
        seen.append(ctx.step.name)
        return {"v": ctx.step.name}
    p = Pipeline(name="t1", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", depends_on=["a"]),
        _ex_step("c", depends_on=["b"]),
    ])
    r = run_pipeline(p, handlers={"custom": h})
    assert r.finished_reason == "ok"
    assert seen == ["a", "b", "c"]
    # No cache was passed, so cache_misses is 0 (the counter is cache-only).
    assert r.cache_misses == 0
    assert r.cache_hits == 0
    # All three steps are present in the report.
    assert set(r.outputs.keys()) == {"a", "b", "c"}


def test_executor_cache_hit_skips_handler(tmp_path: Path) -> None:
    """Second run with the same inputs must produce cache hits, not call the handler."""
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline, StepOutputCache
    calls = {"n": 0}
    def h(ctx):
        calls["n"] += 1
        return {"v": 1}
    p = Pipeline(name="c1", version=1, steps=[_ex_step("a")])
    cache = StepOutputCache(root=str(tmp_path / "cache"))
    r1 = run_pipeline(p, handlers={"custom": h}, cache=cache)
    r2 = run_pipeline(p, handlers={"custom": h}, cache=cache)
    assert r1.cache_misses == 1 and r1.cache_hits == 0
    assert r2.cache_misses == 0 and r2.cache_hits == 1
    assert calls["n"] == 1  # handler called only once across both runs


def test_executor_when_gate_skips_step(tmp_path: Path) -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    called = {"n": 0}
    def h(ctx):
        called["n"] += 1
        return {"v": 1}
    p = Pipeline(name="g1", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", depends_on=["a"], when="a.v == 99"),
        _ex_step("c", depends_on=["a"], when="a.v == 1"),
    ])
    r = run_pipeline(p, handlers={"custom": h})
    assert "b" in r.skipped_steps
    assert "c" not in r.skipped_steps
    assert r.outputs["b"].skipped is True
    assert r.outputs["b"].value is None
    assert r.outputs["c"].skipped is False
    # a and c ran (handler called twice), b did not.
    assert called["n"] == 2


def test_executor_when_expression_error_finishes_with_error() -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="g2", version=1, steps=[
        _ex_step("a", when="a + 1"),  # + is not in the when-subset
    ])
    r = run_pipeline(p, handlers={"custom": lambda ctx: {"v": 1}})
    assert r.finished_reason == "error"
    assert r.failed_step == "a"
    assert r.outputs["a"].error is not None


def test_executor_retry_on_transient_then_succeed(tmp_path: Path) -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import TransientError
    from dataSyn.pipeline.executor import run_pipeline
    calls = {"n": 0}
    def flaky(ctx):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("transient")
        return {"v": "ok"}
    p = Pipeline(name="r1", version=1, steps=[_ex_step("a", retry=3)])
    r = run_pipeline(p, handlers={"custom": flaky})
    assert r.finished_reason == "ok"
    assert r.outputs["a"].attempts == 3
    assert calls["n"] == 3


def test_executor_retry_exhausted_finishes_with_error() -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.errors import TransientError
    from dataSyn.pipeline.executor import run_pipeline
    def always_fails(ctx):
        raise TransientError("nope")
    p = Pipeline(name="r2", version=1, steps=[_ex_step("a", retry=2)])
    r = run_pipeline(p, handlers={"custom": always_fails})
    # NOTE: current implementation only catches the final non-DataSyn exception
    # as permanent; TransientError that exhausts retries still raises last_err
    # and the run finishes with finished_reason=error. The output step carries
    # the error message.
    assert r.finished_reason == "error"
    assert r.failed_step == "a"
    assert r.outputs["a"].attempts == 3  # 1 + retry=2


def test_executor_permanent_failure_short_circuits() -> None:
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.errors import FatalError
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="r3", version=1, steps=[
        PipelineStep(name="a", kind=PipelineStepKind(value="custom"),
                     depends_on=[], retry=0, when=None, cacheable=True),
        PipelineStep(name="b", kind=PipelineStepKind(value="custom"),
                     depends_on=["a"], retry=0, when=None, cacheable=True),
    ])
    def boom(ctx):
        raise FatalError("nope")
    r = run_pipeline(p, handlers={"custom": boom})
    assert r.finished_reason == "error"
    assert r.failed_step == "a"
    assert "b" not in r.outputs
    assert r.outputs["a"].error is not None


def test_executor_cost_budget_kill_switch() -> None:
    from dataSyn.models_schemas import Pipeline, RunBudget
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="b1", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", depends_on=["a"]),
    ])
    # Pre-charge cost past the cap; the very first step should be skipped.
    r = run_pipeline(
        p,
        handlers={"custom": lambda ctx: {"v": 1}},
        cost_charged_usd=10.0,
        budget=RunBudget(max_cost_usd=0.0),
    )
    assert r.finished_reason == "budget"
    assert r.outputs == {}
    assert r.failed_step is None


def test_executor_wallclock_budget_kill_switch() -> None:
    from dataSyn.models_schemas import Pipeline, RunBudget
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="b2", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", depends_on=["a"]),
    ])
    r = run_pipeline(
        p,
        handlers={"custom": lambda ctx: {"v": 1}},
        budget=RunBudget(max_wallclock_s=1, max_cost_usd=10.0),
    )
    # The default run takes well under 1 second; this should run to completion.
    assert r.finished_reason == "ok"
    # Now test the kill switch: budget already exceeded at entry.
    # We simulate by pre-charging cost; combined budget is the OR of any hit.
    p2 = Pipeline(name="b3", version=1, steps=[_ex_step("a")])
    r2 = run_pipeline(
        p2,
        handlers={"custom": lambda ctx: {"v": 1}},
        cost_charged_usd=100.0,
        budget=RunBudget(max_wallclock_s=1, max_cost_usd=10.0),
    )
    assert r2.finished_reason == "budget"


def test_executor_parallel_group_with_threads() -> None:
    """A diamond DAG must run the two parallel branches concurrently."""
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    import time
    def slow(_ctx):
        time.sleep(0.2)
        return {"v": 1}
    p = Pipeline(name="p1", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", kind="custom", depends_on=["a"]),
        _ex_step("c", kind="custom", depends_on=["a"]),
        _ex_step("d", kind="custom", depends_on=["b", "c"]),
    ])
    t0 = time.monotonic()
    r = run_pipeline(p, handlers={"custom": slow})
    elapsed = time.monotonic() - t0
    assert r.finished_reason == "ok"
    # If b and c run in parallel the wallclock is ~0.2s; sequentially it would be ~0.4s.
    # Allow generous slack for CI / busy hosts.
    # Diamond: a (0.2s) -> (b, c) parallel (0.2s) -> d (0.2s) = ~0.6s wallclock
    # when the parallel branches actually run concurrently. A fully sequential
    # execution would take ~0.8s. The parallel wallclock is well below 0.7s.
    assert elapsed < 0.7, f"expected < 0.7s (parallel diamond), got {elapsed:.3f}s"
    # And above all 4 sequential groups of 0.2s = 0.8s, so it should also be
    # comfortably under 0.7s.
    assert elapsed < 0.8 - 0.1, f"sequential fallback would take >= 0.8s, got {elapsed:.3f}s"


def test_executor_default_handler_passthrough() -> None:
    """When a kind has no registered handler, the default handler runs."""
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="d1", version=1, steps=[
        _ex_step("a"),
        _ex_step("b", depends_on=["a"]),
    ])
    r = run_pipeline(p)  # no handlers arg
    assert r.finished_reason == "ok"
    # Default handler tags the output with the step name.
    assert r.outputs["a"].value["step"] == "a"
    # The "based_on" dict carries the upstream step outputs plus the
    # __initial__ injection, so we assert on the upstream piece.
    assert r.outputs["b"].value["based_on"]["a"] == r.outputs["a"].value


def test_executor_cache_key_collision_safe(tmp_path: Path) -> None:
    """The cross-field validator rejects duplicate step names.

    Even if the schema allowed it, the cache key includes the step name,
    so two distinct steps with the same name would collide on disk. The
    defense-in-depth is to reject the duplicate at validation time.
    """
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.errors import FatalError
    from dataSyn.pipeline.dag import _validate_dag
    p = Pipeline(name="k1", version=1, steps=[
        PipelineStep(name="a", kind=PipelineStepKind(value="custom"), model_id="m1"),
        PipelineStep(name="a", kind=PipelineStepKind(value="custom"), model_id="m2"),
    ])
    with pytest.raises(FatalError) as exc:
        _validate_dag(p)
    assert "duplicate" in str(exc.value).lower()


def test_executor_empty_pipeline_rejected_at_schema() -> None:
    """A Pipeline with zero steps is rejected by the strict schema
    (steps has min_length=1), so run_pipeline never sees it. Verify the
    schema check at construction time."""
    from dataSyn.models_schemas import Pipeline
    with pytest.raises(Exception) as exc:
        Pipeline(name="empty", version=1, steps=[])
    assert "steps" in str(exc.value).lower() or "at least 1" in str(exc.value).lower()


def test_executor_initial_context_seed() -> None:
    """Handlers can read initial_context via the when-expression context."""
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="i1", version=1, steps=[
        _ex_step("a", when="seed > 0"),
    ])
    r = run_pipeline(p, handlers={"custom": lambda ctx: {"v": 1}}, initial_context={"seed": 1})
    assert r.finished_reason == "ok"
    assert r.outputs["a"].skipped is False
    r2 = run_pipeline(p, handlers={"custom": lambda ctx: {"v": 1}}, initial_context={"seed": 0})
    assert "a" in r2.skipped_steps


def test_executor_cacheable_false_skips_cache(tmp_path: Path) -> None:
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline, StepOutputCache
    calls = {"n": 0}
    def h(ctx):
        calls["n"] += 1
        return {"v": 1}
    p = Pipeline(name="nc1", version=1, steps=[
        PipelineStep(name="a", kind=PipelineStepKind(value="custom"), cacheable=False),
    ])
    cache = StepOutputCache(root=str(tmp_path / "cache"))
    r1 = run_pipeline(p, handlers={"custom": h}, cache=cache)
    r2 = run_pipeline(p, handlers={"custom": h}, cache=cache)
    # No cache hit because cacheable=False; handler runs every time.
    assert r1.cache_hits == 0 and r2.cache_hits == 0
    assert calls["n"] == 2


def test_executor_async_handler_awaited() -> None:
    """An async handler should be awaited; the executor must not return a coroutine."""
    import asyncio
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    async def ah(ctx):
        await asyncio.sleep(0)
        return {"v": "async_ok"}
    p = Pipeline(name="as1", version=1, steps=[_ex_step("a")])
    r = run_pipeline(p, handlers={"custom": ah})
    assert r.finished_reason == "ok"
    assert r.outputs["a"].value == {"v": "async_ok"}


def test_executor_execution_report_to_dict_round_trip() -> None:
    from dataSyn.models_schemas import Pipeline
    from dataSyn.pipeline.executor import run_pipeline
    p = Pipeline(name="r1", version=1, steps=[_ex_step("a")])
    r = run_pipeline(p, handlers={"custom": lambda ctx: {"v": 1}})
    d = r.to_dict()
    assert d["pipeline"] == "r1"
    assert d["version"] == 1
    assert d["finished_reason"] == "ok"
    assert "a" in d["outputs"]
    assert d["outputs"]["a"]["cache_hit"] is False
    assert isinstance(d["total_elapsed_s"], float)


# ---------------------------------------------------------------------------
# pipeline.handlers
# ---------------------------------------------------------------------------


def test_handlers_default_registry_includes_dedup() -> None:
    from dataSyn.pipeline.handlers.registry import default_handlers
    handlers = default_handlers()
    assert "dedup" in handlers
    # kinds without a built-in handler are absent; the executor falls back
    # to the passthrough handler for those.
    assert "answer" not in handlers
    assert "custom" not in handlers


def test_dedup_handler_collapses_identical_records(tmp_path: Path) -> None:
    """End-to-end: the dedup handler must collapse a cluster of identical
    records and expose the DedupReport fields to downstream steps."""
    import json as _json
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline
    from dataSyn.pipeline.handlers.registry import default_handlers
    from dataSyn.storage.fake import FakeStorage

    s = FakeStorage()
    text = "this is the canonical answer that will appear in every duplicate"
    # Two records in the same 2-hex shard so the FAISS index sees them.
    s.put("records/r_00aa.json", _json.dumps({"id": "r_00aa", "answer": text, "l3_score": 0.7}).encode("utf-8"))
    s.put("records/r_00bb.json", _json.dumps({"id": "r_00bb", "answer": text, "l3_score": 0.5}).encode("utf-8"))
    s.put("records/r_00cc.json", _json.dumps({"id": "r_00cc", "answer": "a totally different answer", "l3_score": 0.6}).encode("utf-8"))

    p = Pipeline(name="e2e_dedup", version=1, steps=[
        PipelineStep(name="sweep", kind=PipelineStepKind(value="dedup")),
    ])
    r = run_pipeline(
        p,
        handlers=default_handlers(),
        initial_context={"storage": s},
    )
    assert r.finished_reason == "ok"
    sweep = r.outputs["sweep"].value
    assert sweep["clusters"] == 1
    # Two identical records -> a single cluster. The duplicates counter
    # records the number of union-find merges; with N identical records
    # this is N-1, here 1 merge from 2 records. The third record is
    # unique and contributes nothing.
    assert sweep["duplicates"] >= 1
    assert sweep["__step__"] == "sweep"


def test_dedup_handler_skipped_when_no_storage() -> None:
    """The handler must raise FatalError if initial_context has no storage."""
    from dataSyn.errors import FatalError
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline
    from dataSyn.pipeline.handlers.registry import default_handlers

    p = Pipeline(name="e2e_nostorage", version=1, steps=[
        PipelineStep(name="sweep", kind=PipelineStepKind(value="dedup")),
    ])
    r = run_pipeline(p, handlers=default_handlers(), initial_context={})
    assert r.finished_reason == "error"
    assert r.failed_step == "sweep"
    assert "storage" in r.outputs["sweep"].error.lower()


def test_dedup_then_publish_pipeline() -> None:
    """sweep -> publish(when duplicates>0): publish runs only when there
    are duplicates, and is skipped when the dataset is unique."""
    import json as _json
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline
    from dataSyn.pipeline.handlers.registry import default_handlers
    from dataSyn.storage.fake import FakeStorage

    # Case 1: duplicates present -> publish should run.
    s = FakeStorage()
    text = "the canonical answer appears twice"
    s.put("records/r_00aa.json", _json.dumps({"id": "r_00aa", "answer": text, "l3_score": 0.9}).encode("utf-8"))
    s.put("records/r_00bb.json", _json.dumps({"id": "r_00bb", "answer": text, "l3_score": 0.5}).encode("utf-8"))
    p = Pipeline(name="pub", version=1, steps=[
        PipelineStep(name="sweep", kind=PipelineStepKind(value="dedup")),
        PipelineStep(name="publish", kind=PipelineStepKind(value="audit"), depends_on=["sweep"], when="sweep.duplicates > 0"),
    ])
    r = run_pipeline(p, handlers=default_handlers(), initial_context={"storage": s})
    assert r.finished_reason == "ok"
    assert "publish" not in r.skipped_steps
    # The publish step used the default passthrough handler, so its value
    # is the joined inputs (sweep output) with the step tag.
    pub = r.outputs["publish"].value
    assert pub["step"] == "publish"
    assert pub["based_on"]["sweep"]["duplicates"] >= 1

    # Case 2: no duplicates -> publish should be skipped.
    s2 = FakeStorage()
    s2.put("records/r_00cc.json", _json.dumps({"id": "r_00cc", "answer": "answer one", "l3_score": 0.5}).encode("utf-8"))
    s2.put("records/r_00dd.json", _json.dumps({"id": "r_00dd", "answer": "answer two", "l3_score": 0.5}).encode("utf-8"))
    r2 = run_pipeline(p, handlers=default_handlers(), initial_context={"storage": s2})
    assert "publish" in r2.skipped_steps
    assert r2.outputs["publish"].skipped is True


def test_dedup_handler_cache_hit_on_second_run(tmp_path: Path) -> None:
    """The executor caches the dedup output by step identity + inputs;
    a second run against the same storage should be a cache hit, and
    the handler should not be re-invoked."""
    import json as _json
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline, StepOutputCache
    from dataSyn.pipeline.handlers.registry import default_handlers
    from dataSyn.storage.fake import FakeStorage

    s = FakeStorage()
    s.put("records/r_00aa.json", _json.dumps({"id": "r_00aa", "answer": "same", "l3_score": 0.5}).encode("utf-8"))
    s.put("records/r_00bb.json", _json.dumps({"id": "r_00bb", "answer": "same", "l3_score": 0.5}).encode("utf-8"))
    p = Pipeline(name="cache", version=1, steps=[
        PipelineStep(name="sweep", kind=PipelineStepKind(value="dedup")),
    ])
    cache = StepOutputCache(root=str(tmp_path / "cache"))
    r1 = run_pipeline(p, handlers=default_handlers(), initial_context={"storage": s}, cache=cache)
    r2 = run_pipeline(p, handlers=default_handlers(), initial_context={"storage": s}, cache=cache)
    assert r1.cache_misses == 1 and r1.cache_hits == 0
    assert r2.cache_misses == 0 and r2.cache_hits == 1
    # The same DedupReport should be returned both times (cache hit).
    assert r1.outputs["sweep"].value == r2.outputs["sweep"].value


def test_dedup_handler_picks_up_initial_context_storage() -> None:
    """The handler must read storage from ctx.inputs["__initial__"]["storage"]."""
    from dataSyn.pipeline.executor import StepContext
    from dataSyn.pipeline.handlers.dedup import make_dedup_handler
    from dataSyn.models_schemas import PipelineStep, PipelineStepKind
    from dataSyn.storage.fake import FakeStorage
    import json as _json

    s = FakeStorage()
    s.put("records/r1.json", _json.dumps({"id": "r1", "answer": "only one record", "l3_score": 0.5}).encode("utf-8"))
    handler = make_dedup_handler()
    step = PipelineStep(name="x", kind=PipelineStepKind(value="dedup"))
    ctx = StepContext(
        step=step,
        inputs={"__initial__": {"storage": s}, "upstream_name": {"some": "value"}},
        cache_key="abc",
        attempt=1,
    )
    out = handler(ctx)
    assert out["__step__"] == "x"
    assert out["clusters"] == 0  # single record, no cluster


def test_executor_propagates_initial_context_to_handlers() -> None:
    """The executor must inject initial_context into ctx.inputs as __initial__."""
    from dataSyn.models_schemas import Pipeline, PipelineStep, PipelineStepKind
    from dataSyn.pipeline.executor import run_pipeline
    seen: list[dict[str, object]] = []
    def probe(ctx):
        seen.append(dict(ctx.inputs))
        return {"v": 1}
    p = Pipeline(name="probe", version=1, steps=[
        PipelineStep(name="a", kind=PipelineStepKind(value="custom")),
    ])
    r = run_pipeline(p, handlers={"custom": probe}, initial_context={"my_key": 42})
    assert r.finished_reason == "ok"
    assert seen[0]["__initial__"] == {"my_key": 42}

