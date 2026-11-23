from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch


def _dtype(name: str) -> torch.dtype:
    values = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in values:
        raise ValueError(f"Unsupported torch_dtype: {name}")
    return values[name]


def load_model_and_tokenizer(config: Dict[str, Any], training: bool = False) -> Tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_config = config["model"]
    model_name = model_config["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=bool(model_config.get("trust_remote_code", False))
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {
        "torch_dtype": _dtype(model_config.get("torch_dtype", "bfloat16")),
        "device_map": "auto",
        "trust_remote_code": bool(model_config.get("trust_remote_code", False)),
    }
    if training:
        model_kwargs["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if training:
        model.config.use_cache = False
    return model, tokenizer


def attach_lora(model: Any, config: Dict[str, Any]) -> Any:
    from peft import LoraConfig, TaskType, get_peft_model

    lora = config["lora"]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias="none",
    )
    return get_peft_model(model, peft_config)


def merge_adapter(config: Dict[str, Any], adapter_path: Path, output_path: Path) -> None:
    from peft import PeftModel

    base, tokenizer = load_model_and_tokenizer(config, training=False)
    merged = PeftModel.from_pretrained(base, str(adapter_path)).merge_and_unload()
    output_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
