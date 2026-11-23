from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping: {config_path}")
    config["_config_dir"] = str(config_path.parent)
    # Shipped configs live in <project>/configs; all relative artifact paths are
    # intentionally resolved from the project root so commands work from any cwd.
    config["_project_dir"] = str(config_path.parent.parent)
    validate_method_config(config)
    return config


def resolve_path(config: Dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (Path(config["_project_dir"]) / path).resolve()


def validate_method_config(config: Dict[str, Any]) -> None:
    fingerprint = config["fingerprint"]
    references = config["reference_selection"]
    training = config["training"]
    verification = config["verification"]

    if fingerprint.get("prompt_mode") != "secret_only":
        raise ValueError("fingerprint.prompt_mode must be 'secret_only'.")
    if fingerprint.get("token_selection_strategy") != "fixed_rank_window":
        raise ValueError("fingerprint.token_selection_strategy must be 'fixed_rank_window'.")
    if fingerprint.get("first_token_strategy") != "greedy":
        raise ValueError("fingerprint.first_token_strategy must be 'greedy'.")
    secret_keys = fingerprint.get("secret_keys")
    if not isinstance(secret_keys, list) or not all(str(value).strip() for value in secret_keys):
        raise ValueError("fingerprint.secret_keys must be a non-empty list of private prompts.")
    if len(secret_keys) != int(fingerprint.get("num_unique_pairs", 0)):
        raise ValueError("num_unique_pairs must equal the number of secret_keys.")
    if len(set(map(str, secret_keys))) != len(secret_keys):
        raise ValueError("fingerprint.secret_keys must be unique.")
    if int(fingerprint.get("replications_per_pair", 0)) < 1:
        raise ValueError("replications_per_pair must be positive.")
    min_tokens = int(fingerprint.get("min_response_tokens", 0))
    max_tokens = int(fingerprint.get("max_response_tokens", 0))
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("Invalid fingerprint response-length range.")
    rank_min = int(fingerprint.get("candidate_rank_min", 0))
    rank_max = int(fingerprint.get("candidate_rank_max", 0))
    if rank_min < 1 or rank_max < rank_min:
        raise ValueError("Invalid fingerprint probability-rank range.")
    if int(references.get("target_count", 0)) < 1:
        raise ValueError("reference_selection.target_count must be positive.")
    if training.get("mode") != "gradient_modulation":
        raise ValueError("training.mode must be 'gradient_modulation'.")
    if "modulation_alpha" in training:
        raise ValueError("training.modulation_alpha is obsolete; use beta_align for the differentiable penalty.")
    for key in ("fingerprint_weight", "beta_align"):
        value = float(training.get(key, -1))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be finite and non-negative.")
    if training.get("strict_alignment") is not True:
        raise ValueError("training.strict_alignment must be true.")
    targets = training.get("alignment_target_modules", [])
    if not isinstance(targets, list) or len(targets) != 2 or set(targets) != {"q_proj", "v_proj"}:
        raise ValueError("training.alignment_target_modules must contain q_proj and v_proj.")
    for key in ("epochs", "gradient_accumulation_steps", "alignment_interval"):
        if int(training.get(key, 0)) < 1:
            raise ValueError(f"training.{key} must be positive.")
    if not isinstance(training.get("alignment_one_microbatch_per_update"), bool):
        raise ValueError("training.alignment_one_microbatch_per_update must be a boolean.")
    threshold = float(verification.get("similarity_threshold", -1))
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("verification.similarity_threshold must be in [-1, 1].")
    queries = int(verification.get("queries_per_pair", 0))
    required = int(verification.get("required_passes", 0))
    if queries < 1 or required < 1 or required > queries:
        raise ValueError("Verification requires 1 <= required_passes <= queries_per_pair.")
