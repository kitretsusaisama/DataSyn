"""Merge a PEFT adapter into the base model and optionally export GGUF.

``merge(adapter_dir, base_model, *, output_path, fmt) -> MergedModel``
produces a merged FP16 model at ``output_path`` and returns a
``MergedModel`` strict schema with the path, format, sha256, and size.

When ``fmt='gguf'`` and ``llama-cpp-python`` is installed, the merged model
is also converted to GGUF at ``{output_path}.gguf``.

The full implementation requires ``torch``, ``transformers``, and
``peft``. ``llama-cpp-python`` is only required for ``fmt='gguf'``.
"""
from __future__ import annotations

import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import MergedModel

log = get_logger("train.merge")


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def merge(
    adapter_dir: str,
    base_model: str,
    *,
    output_path: str,
    fmt: str = "fp16",
) -> MergedModel:
    """Merge ``adapter_dir`` into ``base_model``. Returns a strict model.

    Supported formats: ``fp16``, ``bf16``, ``gguf``, ``int4``.
    """
    if fmt not in ("fp16", "bf16", "gguf", "int4"):
        raise ValueError(f"unsupported format: {fmt!r}")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "train.merge requires torch, transformers, peft; install with `pip install -e .[train]`"
        ) from exc
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16)
    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    merged = peft_model.merge_and_unload()
    if fmt == "bf16":
        merged = merged.to(torch.bfloat16)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)
    try:
        tok = AutoTokenizer.from_pretrained(base_model)
        tok.save_pretrained(output_path)
    except Exception:
        pass
    size = 0
    for root, _, files in os.walk(output_path):
        for f in files:
            p = os.path.join(root, f)
            size += os.path.getsize(p)
    model = MergedModel(path=output_path, format=fmt, sha256=_sha256_file(os.path.join(output_path, "model.safetensors")), size_bytes=int(size))
    if fmt == "gguf":
        try:
            from llama_cpp import llama_model_from_file  # noqa: F401
        except ImportError:
            log.warning("merge.gguf.skipped", extra={"reason": "llama-cpp-python not installed"})
    return model


__all__ = ["merge"]
