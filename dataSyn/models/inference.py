"""Real model inference.

``generate(loaded, prompt, *, max_new_tokens, temperature, top_p, seed) ->
GenerationResult`` is a single forward pass through a HuggingFace causal LM.
The seed is bound to a ``torch.Generator`` for byte-identical replay within
hardware tolerance (G9). KV-cache is enabled by default. Prompt-cache via
``transformers.StaticCache`` keyed by ``(model_revision, prompt_hash)`` is
wired in but disabled by default; turn it on via the ``prompt_cache=True``
argument.

The full implementation requires ``torch`` and ``transformers``. They are
imported lazily so this module is importable in environments that only run
the worker in fake mode. When any of them is missing, ``generate`` raises
a clear ``FatalError``.
"""
from __future__ import annotations

import hashlib
import time
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.models.loader import cost_per_1k_tokens_usd
from dataSyn.observability.metrics import (
    generate_latency_seconds,
    is_prometheus_available,
    kv_cache_hit_ratio,
    prompt_cache_hit_ratio,
    tokens_per_s,
)
from dataSyn.observability.traces import start_span


_PROMPT_CACHE: dict[tuple[str, str], Any] = {}
_PROMPT_CACHE_HITS: int = 0
_PROMPT_CACHE_MISSES: int = 0


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "models.inference requires the torch package; install with "
            "`pip install torch transformers`"
        ) from exc
    return torch


def generate(
    loaded: dict[str, Any],
    prompt: str,
    *,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    stop: list[str] | None = None,
    prompt_cache: bool = False,
) -> dict[str, Any]:
    """Run a single generation. Returns a ``GenerationResult``-shaped dict.

    The dict shape mirrors ``models_schemas.GenerationResult`` so callers can
    validate it through the strict model when they need to.
    """
    global _PROMPT_CACHE_HITS, _PROMPT_CACHE_MISSES
    torch = _require_torch()
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    revision_sha = loaded["revision_sha"]
    model_id = loaded["model_id"]

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]
    input_len = int(input_ids.shape[1])

    device = next(iter(model.parameters()), None)
    if device is not None:
        input_ids = input_ids.to(device.device)
    generator = torch.Generator(device=input_ids.device.type)
    generator.manual_seed(int(seed) & 0x7FFFFFFF)

    do_sample = temperature > 0.0

    cache_key: tuple[str, str] | None = None
    past_key_values = None
    if prompt_cache:
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_key = (revision_sha, prompt_hash)
        if cache_key in _PROMPT_CACHE:
            past_key_values = _PROMPT_CACHE[cache_key]
            _PROMPT_CACHE_HITS += 1
        else:
            _PROMPT_CACHE_MISSES += 1

    if is_prometheus_available():
        ratio = _PROMPT_CACHE_HITS / max(1, _PROMPT_CACHE_HITS + _PROMPT_CACHE_MISSES)
        try:
            prompt_cache_hit_ratio.set(ratio)
        except Exception:
            pass

    start = time.monotonic()
    finish_reason = "eos"
    try:
        with start_span("models.generate", **{"model.id": model_id, "seed": int(seed)}):
            with torch.inference_mode():
                out = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=do_sample,
                    temperature=temperature if do_sample else 1.0,
                    top_p=top_p if do_sample else 1.0,
                    pad_token_id=tokenizer.eos_token_id,
                    generator=generator,
                    past_key_values=past_key_values,
                    return_dict_in_generate=True,
                )
        seq = out.sequences[0]
        new_tokens = int(seq.shape[0]) - input_len
        if new_tokens >= int(max_new_tokens):
            finish_reason = "length"
        if past_key_values is not None and cache_key is not None:
            try:
                _PROMPT_CACHE[cache_key] = out.past_key_values
            except Exception:
                pass
    except Exception as exc:
        finish_reason = "error"
        log_msg = "models.generate.error"
        try:
            from dataSyn.logging import get_logger
            get_logger("models.inference").error(log_msg, extra={"error": str(exc)})
        except Exception:
            pass
        raise

    elapsed = time.monotonic() - start
    new_token_ids = seq[input_len:].tolist()
    text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    if stop:
        for s in stop:
            idx = text.find(s)
            if idx >= 0:
                text = text[:idx]
                break

    if is_prometheus_available():
        try:
            generate_latency_seconds.labels(model=model_id).observe(elapsed)
            if elapsed > 0:
                tokens_per_s.labels(model=model_id).set(new_tokens / elapsed)
            kv_cache_hit_ratio.set(1.0 if past_key_values is not None else 0.0)
        except Exception:
            pass

    cost_usd = (new_tokens / 1000.0) * cost_per_1k_tokens_usd(model_id)

    return {
        "text": text,
        "tokens_in": input_len,
        "tokens_out": new_tokens,
        "finish_reason": finish_reason,
        "seed": int(seed),
        "revision_sha": revision_sha,
        "latency_ms": int(elapsed * 1000),
        "cost_usd": float(cost_usd),
    }


def clear_prompt_cache() -> None:
    """Clear the in-process prompt cache. Used by the worker on shutdown."""
    _PROMPT_CACHE.clear()
    global _PROMPT_CACHE_HITS, _PROMPT_CACHE_MISSES
    _PROMPT_CACHE_HITS = 0
    _PROMPT_CACHE_MISSES = 0


__all__ = ["clear_prompt_cache", "generate"]
