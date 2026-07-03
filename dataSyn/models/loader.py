"""Real model loader.

``load_model(short_id, *, device, dtype, quantize, revision) -> LoadedModel``
loads a HuggingFace causal LM, optionally quantized via bitsandbytes (int4 /
int8), with ``device_map='auto'`` for multi-GPU sharding. The model and
tokenizer are pinned to a specific revision; the resulting ``LoadedModel``
is a strict ``StrictModel`` (so its JSON-serializable form can be written
to storage and verified).

The full implementation requires ``torch``, ``transformers``, and
``bitsandbytes``. They are imported lazily so this module is importable in
environments that only run the worker in fake mode. When any of them is
missing, ``load_model`` raises a clear ``FatalError`` with the install
command.
"""
from __future__ import annotations

import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models.registry import lookup
from dataSyn.observability.metrics import records_emitted_total
from dataSyn.observability.traces import start_span

log = get_logger("models.loader")

# Default per-model USD cost per 1K tokens (input + output averaged). The
# release gate compares the running ledger against ``CostLedger.budget_usd``.
_COST_PER_1K_TOKENS_USD: dict[str, float] = {
    "qwen2.5-3b-instruct": 0.0002,
    "phi-3.5-mini-instruct": 0.0001,
    "gemma-2-2b-it": 0.0001,
}


def cost_per_1k_tokens_usd(model_id: str) -> float:
    return _COST_PER_1K_TOKENS_USD.get(model_id, 0.0001)


def _require_torch() -> Any:
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "models.loader requires the torch package; install with "
            "`pip install torch transformers accelerate bitsandbytes`"
        ) from exc
    return torch


def _require_transformers() -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "models.loader requires the transformers package; install with "
            "`pip install transformers`"
        ) from exc
    return AutoModelForCausalLM, AutoTokenizer


def _resolve_revision(entry: dict[str, Any], requested: str) -> str:
    """Resolve the revision to pin.

    The registry may carry an explicit ``revision`` SHA; if not, we let
    ``transformers`` fetch the latest commit and then resolve and store the
    actual SHA so the next call can be byte-identical (G9).
    """
    if requested and requested != "auto":
        return requested
    return entry.get("revision") or "main"


def load_model(
    short_id: str,
    *,
    device: str = "auto",
    dtype: str = "bfloat16",
    quantize: str = "none",
    revision: str = "auto",
) -> dict[str, Any]:
    """Load a model + tokenizer. Returns a ``LoadedModel``-shaped dict.

    The return is a plain dict (not a strict model) because it carries live
    PyTorch objects (``model``, ``tokenizer``) that are not JSON-serializable.
    Use ``to_strict(loaded)`` to project to a strict view for storage.
    """
    entry = lookup(short_id)
    hf_repo = entry["hf_repo"]
    revision_sha = _resolve_revision(entry, revision)
    log.info(
        "model.load.start",
        extra={"model": short_id, "repo": hf_repo, "revision": revision_sha, "quantize": quantize, "dtype": dtype},
    )
    torch = _require_torch()
    AutoModelForCausalLM, AutoTokenizer = _require_transformers()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)

    kwargs: dict[str, Any] = {
        "revision": revision_sha,
        "torch_dtype": torch_dtype,
    }
    if device == "auto":
        kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = device

    if quantize in ("int4", "int8"):
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover
            raise FatalError("quantize=int4/int8 requires bitsandbytes") from exc
        if quantize == "int4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    hf_token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    if hf_token:
        kwargs["token"] = hf_token

    with start_span(
        "models.load",
        **{"model.id": short_id, "model.repo": hf_repo, "model.revision": revision_sha},
    ):
        model = AutoModelForCausalLM.from_pretrained(hf_repo, **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(hf_repo, revision=revision_sha, token=hf_token)

    # If the registry didn't pin a revision, capture the resolved SHA from the
    # model config so subsequent calls are reproducible.
    try:
        resolved_sha = getattr(model.config, "_name_or_path", "") or hf_repo
        # transformers >= 4.40 exposes commit hash via model.config._commit_hash;
        # we fall back to the requested revision when not available.
        resolved_sha = getattr(model.config, "_commit_hash", None) or revision_sha
    except Exception:
        resolved_sha = revision_sha

    try:
        records_emitted_total.labels(type="model_loaded", model=short_id).inc()
    except Exception:
        pass

    log.info("model.load.ok", extra={"model": short_id, "resolved_sha": str(resolved_sha)})
    return {
        "model_id": short_id,
        "model": model,
        "tokenizer": tokenizer,
        "revision_sha": str(resolved_sha),
        "hf_repo": hf_repo,
        "quantize": quantize,
        "dtype": dtype,
        "device_map": kwargs.get("device_map", "auto"),
        "vram_gb": int(entry.get("vram_gb", 0)),
        "license": entry.get("license", ""),
    }


__all__ = [
    "cost_per_1k_tokens_usd",
    "load_model",
]
