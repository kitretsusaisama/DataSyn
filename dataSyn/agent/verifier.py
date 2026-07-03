"""Per-claim verifier.

``verify(claim, evidence, *, verifier) -> Verdict`` asks the verifier
model (default: Phi-3.5-mini-instruct, or a remote endpoint) to score
whether the claim is supported by the evidence. The verifier returns a
``Verdict`` strict model with ``supported``, ``confidence``, and a reason.

The verifier can be a local ``LoadedModel`` or a remote OpenAI-compatible
endpoint. The agent runtime calls the verifier in parallel with the
planner; their results are merged into a single ``RunResult``.
"""
from __future__ import annotations

import json
import re
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import Verdict

log = get_logger("agent.verifier")

VERIFY_PROMPT = (
    "You are a strict verifier. Given a claim and the evidence that "
    "supports or refutes it, respond ONLY with a JSON object of the form "
    '{"supported": bool, "confidence": float, "reason": string}. '
    "Be specific; no prose outside the JSON."
)


def _parse(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("verifier did not return a JSON object")
    snippet = m.group(0).replace("\n", " ")
    return json.loads(snippet)


def _call_local(verifier: Any, prompt: str, *, seed: int) -> dict[str, Any]:
    from dataSyn.models.inference import generate
    res = generate(verifier, prompt, max_new_tokens=128, temperature=0.0, top_p=1.0, seed=seed)
    return _parse(res["text"])


def _call_remote(endpoint: str, prompt: str, *, seed: int) -> dict[str, Any]:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover
        raise FatalError("remote verifier requires httpx") from exc
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    resp = httpx.post(
        url,
        json={"model": "auto", "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "seed": int(seed)},
        timeout=60.0,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return _parse(text)


def verify(
    claim: str,
    evidence: str,
    *,
    verifier: Any,
    seed: int = 42,
) -> Verdict:
    """Run a single verification. Returns a strict ``Verdict``."""
    if not claim:
        raise FatalError("verify requires a non-empty claim")
    prompt = f"{VERIFY_PROMPT}\n\nClaim: {claim}\n\nEvidence: {evidence}\n\nJSON:"
    if isinstance(verifier, str):
        raw = _call_remote(verifier, prompt, seed=seed)
    else:
        raw = _call_local(verifier, prompt, seed=seed)
    supported = bool(raw.get("supported", False))
    confidence = float(raw.get("confidence", 0.0))
    if not 0.0 <= confidence <= 1.0:
        confidence = max(0.0, min(1.0, confidence))
    return Verdict(
        claim=str(claim)[:4000],
        evidence=str(evidence)[:4000],
        supported=supported,
        confidence=confidence,
        reason=str(raw.get("reason", ""))[:1000],
    )


__all__ = ["verify"]
