"""Content-addressable IDs using blake2b (stdlib).

Same inputs → same ID. Storage backends reject duplicate writes via `put_if_absent`,
which is the foundation of G1 (no duplicate records ever).
"""

from __future__ import annotations

import hashlib
from typing import Final

HASH_BYTES: Final = 32  # 256-bit digest

ID_PREFIXES: Final[dict[str, str]] = {
    "cot": "cot_",
    "sft": "sft_",
    "critique": "crit_",
    "debate": "deb_",
    "tool": "tool_",
    "code": "code_",
    "batch": "batch_",
    "worker": "worker_",
    "manifest": "manifest_",
    "control": "control_",
    "checkpoint": "ckpt_",
}

SEPARATOR: Final = "\x1f"  # ASCII unit separator; cannot appear in user-supplied text.


def record_id(
    *,
    record_type: str,
    category: str,
    domain: str,
    canonical_prompt: str,
    model_revision: str,
    prompt_template_id: str,
    prompt_seed: int,
    nonce: str = "",
) -> str:
    """Compute a deterministic content-addressable record ID.

    The 256-bit blake2b digest is prefixed by `record_type` (e.g. ``cot_<hex>``).
    Two records with identical content (including identical nonce) collide.
    """
    h = hashlib.blake2b(digest_size=HASH_BYTES)
    parts = [
        record_type,
        category,
        domain,
        canonical_prompt,
        model_revision,
        prompt_template_id,
        str(prompt_seed),
        nonce,
    ]
    h.update(SEPARATOR.join(parts).encode("utf-8"))
    prefix = ID_PREFIXES.get(record_type, "")
    return f"{prefix}{h.hexdigest()}"


def payload_hash(payload: bytes | str) -> str:
    """Hash a payload (bytes or str) for journal entries."""
    h = hashlib.blake2b(digest_size=HASH_BYTES)
    if isinstance(payload, str):
        h.update(payload.encode("utf-8"))
    else:
        h.update(payload)
    return h.hexdigest()
