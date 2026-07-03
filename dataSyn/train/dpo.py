"""DPO trainer.

``train_dpo(pairs, base_model, *, output_dir, train_config) -> dict`` runs
DPO over a list of ``DPOPair`` (chosen/rejected). Uses ``trl.DPOTrainer``
with the same LoRA config as ``train.sft``.

The fake pass writes a ``train_config.json`` and the empty ``adapter/``
directory.
"""
from __future__ import annotations

import os
from typing import Any

from dataSyn.errors import FatalError
from dataSyn.logging import get_logger
from dataSyn.models_schemas import TrainConfig
from dataSyn.train.sft import DEFAULT_LORA, _fake_train_sft, _sha256_bytes

log = get_logger("train.dpo")

_FAKE = os.environ.get("DATASYN_FAKE_TRAIN") == "1"


def _real_train_dpo(
    pairs: list[Any],
    base_model: str,
    *,
    output_dir: str,
    train_config: TrainConfig,
) -> dict[str, Any]:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig as PeftLoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:  # pragma: no cover
        raise FatalError(
            "train.dpo requires torch, transformers, datasets, peft, trl, bitsandbytes, "
            "accelerate; install with `pip install -e .[train]`"
        ) from exc
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    ref_model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto")
    lora = PeftLoraConfig(
        r=train_config.lora.r,
        lora_alpha=train_config.lora.alpha,
        lora_dropout=train_config.lora.lora_dropout,
        bias=train_config.lora.bias,
        task_type=train_config.lora.task_type,
        target_modules=train_config.lora.target_modules,
    )
    ds = Dataset.from_list([{"prompt": p.record_id, "chosen": p.chosen, "rejected": p.rejected} for p in pairs])
    dpo_cfg = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=train_config.batch_size,
        gradient_accumulation_steps=train_config.grad_accum,
        num_train_epochs=train_config.num_train_epochs,
        max_steps=train_config.max_steps if train_config.max_steps > 0 else -1,
        learning_rate=train_config.learning_rate,
        warmup_ratio=train_config.warmup_ratio,
        weight_decay=train_config.weight_decay,
        seed=train_config.seed,
        report_to="none",
        bf16=True,
    )
    trainer = DPOTrainer(model=model, ref_model=ref_model, args=dpo_cfg, train_dataset=ds, processing_class=tokenizer)
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    data_blob = b"|".join(
        (p.chosen + "\n" + p.rejected).encode("utf-8")
        for p in pairs
    )
    cfg_path = os.path.join(output_dir, "train_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(train_config.model_dump_json(indent=2))
    return {
        "adapter_dir": output_dir,
        "adapter_sha": _sha256_bytes(b""),
        "data_sha": _sha256_bytes(data_blob),
        "train_config_path": cfg_path,
    }


def train_dpo(
    pairs: list[Any],
    base_model: str,
    *,
    output_dir: str,
    train_config: TrainConfig | None = None,
) -> dict[str, Any]:
    cfg = train_config or TrainConfig(
        seed=42,
        data_sha256="0" * 64,
        base_model_sha="0" * 40,
        tokenizer_sha="0" * 40,
        lora=DEFAULT_LORA,
        learning_rate=5e-5,
        batch_size=2,
        grad_accum=8,
        num_train_epochs=1,
        max_steps=-1,
    )
    if _FAKE:
        return _fake_train_sft(
            [{"question": p.record_id, "answer": p.chosen} for p in pairs],
            base_model,
            output_dir=output_dir,
            train_config=cfg,
        )
    return _real_train_dpo(pairs, base_model, output_dir=output_dir, train_config=cfg)


__all__ = ["train_dpo"]
