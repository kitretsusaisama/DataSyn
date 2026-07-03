"""QLoRA SFT trainer.

``train_sft(records, base_model, *, output_dir, train_config) -> TrainCard``
runs a QLoRA SFT pass over ``records`` (a list of dicts with at least
``{question, answer}``). The trainer uses ``trl.SFTTrainer`` with
``peft.LoraConfig(r=16, alpha=32, target_modules=q,k,v,o,gate,up,down)``.

The result is a ``TrainCard`` carrying the train config, the adapter SHA,
per-benchmark scores (filled in by ``train.eval``), and ``ok_to_release``.

The full implementation requires ``torch``, ``transformers``, ``peft``,
``trl``, ``bitsandbytes``, and ``accelerate``. They are imported lazily so
this module is importable in environments that only run tests.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import LoraConfigDump, TrainConfig

log = get_logger("train.sft")

_FAKE = os.environ.get("DATASYN_FAKE_TRAIN") == "1"


DEFAULT_LORA = LoraConfigDump(
    r=16,
    alpha=32,
    target_modules=["q", "k", "v", "o", "gate", "up", "down"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fake_train_sft(
    records: list[dict[str, Any]],
    base_model: str,
    *,
    output_dir: str,
    train_config: TrainConfig,
) -> dict[str, Any]:
    """A deterministic fake SFT pass used in tests and CI without GPU.

    Writes a ``train_config.json`` and an empty ``adapter/`` directory at
    ``output_dir``. The adapter SHA is the SHA-256 of the empty bytes; the
    data SHA is the SHA-256 of the joined records.
    """
    os.makedirs(output_dir, exist_ok=True)
    cfg_path = os.path.join(output_dir, "train_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(train_config.model_dump_json(indent=2))
    data_blob = b"|".join(
        (r.get("question", "") + "\n" + r.get("answer", "")).encode("utf-8")
        for r in records
    )
    data_sha = _sha256_bytes(data_blob)
    adapter_dir = os.path.join(output_dir, "adapter")
    os.makedirs(adapter_dir, exist_ok=True)
    open(os.path.join(adapter_dir, "adapter_model.fake"), "wb").close()
    return {
        "adapter_dir": adapter_dir,
        "adapter_sha": _sha256_bytes(b""),
        "data_sha": data_sha,
        "train_config_path": cfg_path,
    }


def _real_train_sft(
    records: list[dict[str, Any]],
    base_model: str,
    *,
    output_dir: str,
    train_config: TrainConfig,
) -> dict[str, Any]:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig as PeftLoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
        )
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "train.sft requires torch, transformers, datasets, peft, trl, "
            "bitsandbytes, accelerate; install with "
            "`pip install -e .[train]`"
        ) from exc
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    lora = PeftLoraConfig(
        r=train_config.lora.r,
        lora_alpha=train_config.lora.alpha,
        lora_dropout=train_config.lora.lora_dropout,
        bias=train_config.lora.bias,
        task_type=train_config.lora.task_type,
        target_modules=train_config.lora.target_modules,
    )
    model = get_peft_model(model, lora)
    ds = Dataset.from_list([{"text": f"{r.get('question','')}\n{r.get('answer','')}"} for r in records])
    sft_cfg = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=train_config.batch_size,
        gradient_accumulation_steps=train_config.grad_accum,
        num_train_epochs=train_config.num_train_epochs,
        max_steps=train_config.max_steps if train_config.max_steps > 0 else -1,
        learning_rate=train_config.learning_rate,
        warmup_ratio=train_config.warmup_ratio,
        weight_decay=train_config.weight_decay,
        seed=train_config.seed,
        save_strategy="steps",
        save_steps=100,
        logging_steps=10,
        bf16=True,
        report_to="none",
    )
    trainer = SFTTrainer(model=model, args=sft_cfg, train_dataset=ds, processing_class=tokenizer)
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    data_blob = b"|".join(
        (r.get("question", "") + "\n" + r.get("answer", "")).encode("utf-8")
        for r in records
    )
    data_sha = _sha256_bytes(data_blob)
    cfg_path = os.path.join(output_dir, "train_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(train_config.model_dump_json(indent=2))
    return {
        "adapter_dir": output_dir,
        "adapter_sha": _sha256_file(os.path.join(output_dir, "adapter_model.safetensors")),
        "data_sha": data_sha,
        "train_config_path": cfg_path,
    }


def train_sft(
    records: list[dict[str, Any]],
    base_model: str,
    *,
    output_dir: str,
    train_config: TrainConfig | None = None,
) -> dict[str, Any]:
    """Run QLoRA SFT. Returns a dict shaped like the train-card result.

    The full dict includes the train config, the adapter SHA, the data
    SHA, and the adapter path. ``train.eval`` consumes it to produce the
    final ``TrainCard``.
    """
    cfg = train_config or TrainConfig(
        seed=42,
        data_sha256="0" * 64,
        base_model_sha="0" * 40,
        tokenizer_sha="0" * 40,
        lora=DEFAULT_LORA,
        learning_rate=2e-4,
        batch_size=4,
        grad_accum=4,
        num_train_epochs=1,
        max_steps=-1,
    )
    if _FAKE:
        return _fake_train_sft(records, base_model, output_dir=output_dir, train_config=cfg)
    return _real_train_sft(records, base_model, output_dir=output_dir, train_config=cfg)


__all__ = ["DEFAULT_LORA", "train_sft"]
