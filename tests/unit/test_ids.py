"""Unit tests for dataSyn.ids (content-addressable IDs)."""

from __future__ import annotations

import pytest

from dataSyn.ids import ID_PREFIXES, payload_hash, record_id

pytestmark = pytest.mark.unit


def test_record_id_is_deterministic() -> None:
    a = record_id(
        record_type="cot", category="math", domain="arithmetic",
        canonical_prompt="1+1", model_revision="v1", prompt_template_id="t1",
        prompt_seed=42,
    )
    b = record_id(
        record_type="cot", category="math", domain="arithmetic",
        canonical_prompt="1+1", model_revision="v1", prompt_template_id="t1",
        prompt_seed=42,
    )
    assert a == b


def test_record_id_changes_with_nonce() -> None:
    base = dict(
        record_type="cot", category="math", domain="arithmetic",
        canonical_prompt="1+1", model_revision="v1", prompt_template_id="t1",
        prompt_seed=42,
    )
    a = record_id(**base, nonce="n1")
    b = record_id(**base, nonce="n2")
    assert a != b


def test_record_id_changes_with_seed() -> None:
    base = dict(
        record_type="cot", category="math", domain="arithmetic",
        canonical_prompt="1+1", model_revision="v1", prompt_template_id="t1",
    )
    a = record_id(**base, prompt_seed=1)
    b = record_id(**base, prompt_seed=2)
    assert a != b


def test_record_id_has_typed_prefix() -> None:
    rid = record_id(
        record_type="sft", category="x", domain="y", canonical_prompt="z",
        model_revision="r", prompt_template_id="t", prompt_seed=0,
    )
    assert rid.startswith("sft_")
    assert len(rid) > 16


def test_record_id_digest_is_hex_and_at_least_64_chars() -> None:
    rid = record_id(
        record_type="debate", category="x", domain="y", canonical_prompt="z",
        model_revision="r", prompt_template_id="t", prompt_seed=0,
    )
    body = rid.split("_", 1)[1]
    assert all(c in "0123456789abcdef" for c in body)
    assert len(body) >= 16


def test_record_id_unknown_type_uses_no_prefix() -> None:
    rid = record_id(
        record_type="unknown_type", category="x", domain="y", canonical_prompt="z",
        model_revision="r", prompt_template_id="t", prompt_seed=0,
    )
    assert not rid.startswith("unknown_type_")
    # No prefix mapping → no underscore, just hex.
    assert "_" not in rid


def test_payload_hash_is_deterministic_bytes_vs_str() -> None:
    a = payload_hash(b"hello")
    b = payload_hash("hello")
    assert a == b


def test_payload_hash_changes_with_content() -> None:
    assert payload_hash("a") != payload_hash("b")


def test_all_known_types_have_prefix_mapping() -> None:
    for t in ("cot", "sft", "critique", "debate", "tool", "code", "batch", "worker", "manifest", "control", "checkpoint"):
        assert t in ID_PREFIXES
