from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

from .io import append_jsonl
from .config import validate_method_config


class ResponseDataset(Dataset):
    """Causal-LM examples whose loss is computed only on response tokens."""

    def __init__(self, rows: Sequence[Dict], tokenizer: Any, max_length: int):
        self.examples: List[Dict[str, List[int]]] = []
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        for row in rows:
            prompt_ids = tokenizer.encode(str(row.get("prompt", "")), add_special_tokens=False)
            if row.get("target_tokens") is not None:
                # Preserve the exact rank-selected token sequence. Decode/encode
                # round-trips are not guaranteed for every SentencePiece tokenizer.
                response_ids = [int(value) for value in row["target_tokens"]]
            else:
                response = row.get("response") or row.get("target_response") or ""
                response_ids = tokenizer.encode(str(response), add_special_tokens=False)
            ids = (bos + prompt_ids + response_ids + eos)[:max_length]
            prompt_length = min(len(bos) + len(prompt_ids), len(ids))
            labels = [-100] * prompt_length + ids[prompt_length:]
            if not any(value != -100 for value in labels):
                continue
            example = {"input_ids": ids, "labels": labels}
            if row.get("fingerprint_pair_id") is not None:
                example["fingerprint_pair_id"] = str(row["fingerprint_pair_id"])
            self.examples.append(example)
        if not self.examples:
            raise ValueError("No non-empty training examples were produced.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, List[int]]:
        return self.examples[index]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, examples: Sequence[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        length = max(len(example["input_ids"]) for example in examples)
        ids, masks, labels = [], [], []
        for example in examples:
            padding = length - len(example["input_ids"])
            ids.append(example["input_ids"] + [self.pad_token_id] * padding)
            masks.append([1] * len(example["input_ids"]) + [0] * padding)
            labels.append(example["labels"] + [-100] * padding)
        batch = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        pair_ids = [example.get("fingerprint_pair_id") for example in examples]
        if any(pair_id is not None for pair_id in pair_ids):
            batch["fingerprint_pair_ids"] = pair_ids
        return batch


def _to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _forever(loader: DataLoader):
    """Repeat a loader without the unbounded batch cache used by itertools.cycle."""
    while True:
        yield from loader


def alignment_named_parameters(model, target_modules: Sequence[str]):
    """Select only trainable Q/V LoRA parameters for Equation (6)."""
    selected = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" in name
        and any(target in name.split(".") for target in target_modules)
    ]
    missing = [target for target in target_modules if not any(target in name.split(".") for name, _ in selected)]
    if missing:
        raise ValueError(f"No trainable LoRA alignment parameters found for {missing}.")
    return selected


def cosine_alignment_penalty(g_fp: torch.Tensor, g_sub: torch.Tensor, eps: float = 1e-12):
    """The differentiable 1-cos penalty used by the Llama experiment."""
    g_fp, g_sub = g_fp.reshape(-1).float(), g_sub.reshape(-1).float()
    return 1.0 - torch.dot(g_fp, g_sub) / (torch.norm(g_fp) * torch.norm(g_sub) + eps)


def gradient_consistency_penalty(fp_loss, reference_loss, parameters):
    """Retain both gradient graphs so the penalty contributes second derivatives."""
    gradients = [
        torch.autograd.grad(loss, parameters, retain_graph=True, create_graph=True, allow_unused=True)
        for loss in (fp_loss, reference_loss)
    ]
    if any(all(gradient is None for gradient in group) for group in gradients):
        raise RuntimeError("Alignment gradients are disconnected from the selected Q/V LoRA parameters.")
    vectors = [
        torch.cat([
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1).float()
            for gradient, parameter in zip(group, parameters)
        ])
        for group in gradients
    ]
    penalty = cosine_alignment_penalty(*vectors)
    if not penalty.requires_grad:
        raise RuntimeError("Alignment penalty has no gradient; refusing to train without the Cambium objective.")
    return penalty


def train_fingerprint(
    model: Any,
    tokenizer: Any,
    fingerprint_rows: Sequence[Dict],
    task_rows: Sequence[Dict],
    reference_rows: Sequence[Dict],
    config: Dict[str, Any],
    output_dir: Path | None = None,
    metrics_path: Path | None = None,
) -> List[Dict[str, Any]]:
    validate_method_config(config)
    settings = config["training"]
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    batch_size = int(settings["batch_size"])
    if batch_size != 1:
        raise ValueError(
            "Cambium training currently requires batch_size=1 so each fingerprint "
            "step uses references retrieved for the same fingerprint pair."
        )
    collator = PadCollator(tokenizer.pad_token_id)
    loader_args = {
        "batch_size": batch_size,
        "shuffle": True,
        "collate_fn": collator,
        "num_workers": int(settings.get("num_workers", 0)),
    }
    max_length = int(config["model"]["max_seq_length"])
    fp_loader = DataLoader(ResponseDataset(fingerprint_rows, tokenizer, max_length), **loader_args)
    task_loader = DataLoader(ResponseDataset(task_rows, tokenizer, max_length), **loader_args)
    references_by_pair: Dict[str, List[Dict]] = {}
    for row in reference_rows:
        references_by_pair.setdefault(str(row["fingerprint_pair_id"]), []).append(row)
    reference_iterators = {
        pair_id: _forever(
            DataLoader(ResponseDataset(rows, tokenizer, max_length), **loader_args)
        )
        for pair_id, rows in references_by_pair.items()
    }
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The model has no trainable parameters.")
    alignment_parameters = [parameter for _, parameter in alignment_named_parameters(
        model, settings.get("alignment_target_modules", ["q_proj", "v_proj"])
    )]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    epochs = int(settings["epochs"])
    accumulation = int(settings["gradient_accumulation_steps"])
    total_updates = max(1, math.ceil(len(fp_loader) / accumulation) * epochs)
    warmup = int(total_updates * float(settings["warmup_ratio"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / max(1, warmup))
        if step < warmup
        else max(0.0, (total_updates - step) / max(1, total_updates - warmup)),
    )
    device = next(model.parameters()).device
    model.train()
    optimizer.zero_grad(set_to_none=True)
    task_iterator: Iterable = _forever(task_loader)
    metrics: List[Dict[str, Any]] = []
    if metrics_path is not None and metrics_path.exists():
        metrics_path.unlink()
    global_step = 0
    for epoch in range(epochs):
        for micro_step, fp_batch in enumerate(fp_loader):
            pair_id = str(fp_batch["fingerprint_pair_ids"][0])
            if pair_id not in reference_iterators:
                raise ValueError(f"No task references found for fingerprint pair {pair_id}.")
            fp_loss = model(**_to_device(fp_batch, device), use_cache=False).loss
            task_loss = model(**_to_device(next(task_iterator), device), use_cache=False).loss
            is_update = (micro_step + 1) % accumulation == 0 or micro_step + 1 == len(fp_loader)
            one_alignment = bool(settings.get("alignment_one_microbatch_per_update", True))
            should_align = (
                (is_update or not one_alignment)
                and global_step % int(settings.get("alignment_interval", 1)) == 0
                and float(settings["beta_align"]) > 0
            )
            weight = float(settings["fingerprint_weight"])
            loss = task_loss + weight * fp_loss
            ref_loss = penalty = None
            if should_align:
                ref_loss = model(
                    **_to_device(next(reference_iterators[pair_id]), device), use_cache=False
                ).loss
                penalty = gradient_consistency_penalty(fp_loss, ref_loss, alignment_parameters)
                scale = accumulation if one_alignment else 1
                loss = loss + float(settings["beta_align"]) * scale * penalty
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite Cambium training objective.")
            # Differentiate the complete objective first. Only the resulting
            # final gradients are detached, preserving the penalty contribution.
            final_gradients = torch.autograd.grad(loss / accumulation, parameters, allow_unused=True)
            for parameter, gradient in zip(parameters, final_gradients):
                if gradient is None:
                    continue
                if not torch.isfinite(gradient).all():
                    raise RuntimeError("Non-finite Cambium training gradient.")
                combined = gradient.detach()
                if parameter.grad is None:
                    parameter.grad = combined
                else:
                    parameter.grad.add_(combined)
            fp_value, task_value = float(fp_loss.detach()), float(task_loss.detach())
            ref_value = float(ref_loss.detach()) if ref_loss is not None else None
            penalty_value = float(penalty.detach()) if penalty is not None else None
            total_value = float(loss.detach())
            del final_gradients, fp_loss, task_loss, ref_loss, penalty, loss
            if is_update:
                torch.nn.utils.clip_grad_norm_(parameters, float(settings["max_grad_norm"]))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                row = {
                    "epoch": float(epoch + 1),
                    "step": float(global_step),
                    "fingerprint_loss": fp_value,
                    "task_loss": task_value,
                    "reference_loss": ref_value,
                    "alignment_penalty": penalty_value,
                    "gradient_cosine_similarity": 1.0 - penalty_value if penalty_value is not None else None,
                    "alignment_applied": should_align,
                    "total_loss": total_value,
                }
                metrics.append(row)
                if metrics_path is not None:
                    append_jsonl(metrics_path, row)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
    return metrics
