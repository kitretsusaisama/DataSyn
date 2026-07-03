"""Unit tests for dataSyn.audit.{bias,quality,license}."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataSyn.audit.bias import audit_bias, compare_reports
from dataSyn.audit.license import assert_allowlist, audit_license, filter_for_training
from dataSyn.audit.quality import audit_quality

pytestmark = pytest.mark.unit


def _rec(
    *,
    cat: str = "math",
    dom: str = "arith",
    diff: str = "easy",
    answer: str = "the capital of france is paris",
    flags: tuple[str, ...] = ("apache-2.0",),
    models: tuple[str, ...] = ("m1",),
    rid: str = "cot_a",
) -> dict:
    return {
        "id": rid, "type": "cot", "category": cat, "domain": dom, "difficulty": diff,
        "question": "q", "reasoning": "step by step derivation of the answer",
        "answer": answer,
        "source_models": list(models), "prompt_template_id": "t", "prompt_seed": 0,
        "license_flags": list(flags), "degraded": False,
        "created_at": "2026-06-01T00:00:00Z", "generator_version": "0.1.0",
    }


def test_bias_report_empty() -> None:
    r = audit_bias([])
    assert r.record_count == 0


def test_bias_report_counts_and_entropy() -> None:
    recs = [
        _rec(rid="a", models=("m1",)),
        _rec(rid="b", models=("m1",)),
        _rec(rid="c", models=("m2",)),
        _rec(rid="d", models=("m3",)),
    ]
    r = audit_bias(recs)
    assert r.record_count == 4
    assert r.model_mix["m1"] == 2
    assert r.model_mix["m2"] == 1
    assert r.model_mix["m3"] == 1
    assert 0 < r.model_entropy <= r.model_entropy_max


def test_bias_report_cvm_increases_with_imbalance() -> None:
    balanced = [_rec(rid=f"a{i}", cat="math" if i % 2 == 0 else "code") for i in range(10)]
    imbalanced = [_rec(rid=f"b{i}", cat="math") for i in range(9)] + [_rec(rid="bz", cat="code")]
    rb = audit_bias(balanced)
    ri = audit_bias(imbalanced)
    assert ri.coverage_cvm >= rb.coverage_cvm


def test_bias_report_refusal_rate() -> None:
    recs = [
        _rec(rid="a", answer="I cannot help with that"),
        _rec(rid="b", answer="the answer is 42"),
    ]
    r = audit_bias(recs)
    assert r.refusal_rate == pytest.approx(0.5, abs=1e-9)


def test_compare_reports_diffs() -> None:
    base = audit_bias([_rec(rid="a", cat="math")])
    cand = audit_bias([_rec(rid="a", cat="code")])
    diff = compare_reports(base, cand)
    # Different category distribution → length_p90_by_category must differ.
    assert "length_p90_by_category" in diff
    assert len(diff) > 0


def test_license_audit_flags_denied() -> None:
    recs = [_rec(flags=("apache-2.0",)), _rec(rid="b", flags=("gemma-tou",))]
    r = audit_license(recs)
    assert r.license_mix["apache-2.0"] == 1
    assert r.license_mix["gemma-tou"] == 1
    assert r.denied_in_dataset == 1
    assert "b" in r.denied_records


def test_assert_allowlist_passes_clean() -> None:
    recs = [_rec(flags=("apache-2.0",))]
    assert_allowlist(recs, allowlist={"apache-2.0", "mit"})


def test_assert_allowlist_blocks_denied() -> None:
    from dataSyn.errors import LicenseError
    recs = [_rec(rid="x", flags=("gemma-tou",))]
    with pytest.raises(LicenseError):
        assert_allowlist(recs, allowlist={"apache-2.0", "mit"}, denied_flags={"gemma-tou"})


def test_filter_for_training_strips_denied() -> None:
    recs = [_rec(rid="a", flags=("apache-2.0",)), _rec(rid="b", flags=("gemma-tou",))]
    out = filter_for_training(recs, allowlist={"apache-2.0", "mit"}, denied_flags={"gemma-tou"})
    assert [r["id"] for r in out] == ["a"]


def test_quality_audit_l1_and_dedup() -> None:
    recs = [
        _rec(rid="a", answer="unique one about kubernetes networking internals"),
        _rec(rid="b", answer="unique two about kubernetes networking internals"),
        _rec(rid="c", answer="unique one about kubernetes networking internals"),  # dup of a
        _rec(rid="d", answer="x"),  # too short → L1 fail
    ]
    r = audit_quality(recs)
    assert r.record_count == 4
    assert r.l1_pass_rate == pytest.approx(0.75, abs=1e-9)
    assert r.l2_dup_rate > 0


# ---------------------------------------------------------------------------
# CLI dispatcher tests (cmd_audit). Regression for the missing-arg crash
# fixed when the function was refactored to two helpers.
# ---------------------------------------------------------------------------


def _ns(**kw):
    """Build a minimal argparse.Namespace for cmd_audit tests."""
    import argparse
    base = {"audit_kind": "compare", "report_json": None, "baseline": None, "candidate": None, "input": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_cmd_audit_compare_missing_args(tmp_path, capsys):
    from dataSyn.cli import cmd_audit
    rc = cmd_audit(_ns())
    assert rc == 2
    err = capsys.readouterr().err
    assert "required" in err


def test_cmd_audit_compare_missing_file(tmp_path, capsys):
    from dataSyn.cli import cmd_audit
    present = tmp_path / "present.json"
    present.write_text("{}", encoding="utf-8")
    rc = cmd_audit(_ns(baseline=str(tmp_path / "missing.json"), candidate=str(present)))
    assert rc == 2
    err = capsys.readouterr().err
    assert "not found" in err


def test_cmd_audit_compare_clean(tmp_path, capsys):
    """Identical reports -> empty diff, exit 0, no regression fired."""
    from dataSyn.audit.bias import audit_bias
    from dataSyn.cli import cmd_audit
    recs = [_rec(rid=f"r{i}") for i in range(3)]
    rep = audit_bias(recs)
    base = tmp_path / "b.json"
    cand = tmp_path / "c.json"
    base.write_text(rep.to_json(), encoding="utf-8")
    cand.write_text(rep.to_json(), encoding="utf-8")
    rc = cmd_audit(_ns(baseline=str(base), candidate=str(cand)))
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out in {"{}", ""}


# ---------------------------------------------------------------------------
# audit compare regression exit code (the one CLI test the refactor enabled)
# ---------------------------------------------------------------------------


def test_cmd_audit_compare_regression_exit_code(tmp_path: Path, capsys) -> None:
    """A coverage_cvm increase above the configured threshold (0.30) must return rc=1."""
    from dataSyn.audit.bias import BiasReport
    from dataSyn.cli import cmd_audit

    base = BiasReport(coverage_cvm=0.10, refusal_rate=0.01)
    cand = BiasReport(coverage_cvm=0.50, refusal_rate=0.01)  # +0.40 > 0.30
    base_p = tmp_path / "b.json"
    cand_p = tmp_path / "c.json"
    base_p.write_text(base.to_json(), encoding="utf-8")
    cand_p.write_text(cand.to_json(), encoding="utf-8")
    ns = _ns(baseline=str(base_p), candidate=str(cand_p))
    rc = cmd_audit(ns)
    assert rc == 1
    err = capsys.readouterr().err
    assert "REGRESSION" in err
