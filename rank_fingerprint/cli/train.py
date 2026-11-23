from __future__ import annotations

from rank_fingerprint.config import resolve_path
from rank_fingerprint.io import read_jsonl
from rank_fingerprint.modeling import attach_lora, load_model_and_tokenizer
from rank_fingerprint.references import normalize_task_rows
from rank_fingerprint.training import train_fingerprint
from .common import parse_config


def main() -> None:
    _, config = parse_config("Train LoRA with Cambium gradient modulation.")
    paths = config["paths"]
    model, tokenizer = load_model_and_tokenizer(config, training=True)
    if config["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    model = attach_lora(model, config)
    fingerprints = read_jsonl(resolve_path(config, paths["fingerprint_set_jsonl"]))
    tasks = normalize_task_rows(read_jsonl(resolve_path(config, paths["c4_train_jsonl"])))
    references = read_jsonl(resolve_path(config, paths["task_reference_jsonl"]))
    metrics = train_fingerprint(
        model,
        tokenizer,
        fingerprints,
        tasks,
        references,
        config,
        resolve_path(config, paths["lora_output_dir"]),
        resolve_path(config, paths["train_metrics_jsonl"]),
    )
    print(f"Finished {config['training']['epochs']} epochs and {len(metrics)} optimizer updates.")


if __name__ == "__main__":
    main()
