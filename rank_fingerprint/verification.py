from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def unique_fingerprint_pairs(rows: Sequence[Dict]) -> List[Dict]:
    pairs: Dict[str, Dict] = {}
    for row in rows:
        pairs.setdefault(str(row["fingerprint_pair_id"]), row)
    return [pairs[key] for key in sorted(pairs)]


def verify_response_batch(
    responses: Sequence[str],
    target_response: str,
    embedder: Any,
    threshold: float,
    required_passes: int,
) -> Dict[str, Any]:
    if not responses:
        raise ValueError("At least one response is required for verification.")
    embeddings = np.asarray(
        embedder.encode([target_response, *responses], normalize_embeddings=True)
    )
    target = embeddings[0]
    similarities = embeddings[1:] @ target
    passed = [bool(value >= threshold) for value in similarities]
    pass_count = sum(passed)
    return {
        "similarities": [float(value) for value in similarities],
        "passes": passed,
        "pass_count": pass_count,
        "verified": pass_count >= required_passes,
    }


def query_fingerprint_pair(
    model: Any,
    tokenizer: Any,
    fingerprint: Dict,
    embedder: Any,
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    import torch

    prompt = str(fingerprint["prompt"])
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in dict(encoded).items()}
    temperature = float(settings["temperature"])
    responses: List[str] = []
    model.eval()
    with torch.no_grad():
        for _ in range(int(settings["queries_per_pair"])):
            generation_kwargs = {
                "do_sample": temperature > 0,
                "max_new_tokens": int(settings["max_new_tokens"]),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if temperature > 0:
                generation_kwargs["temperature"] = temperature
            generated = model.generate(**encoded, **generation_kwargs)
            continuation = generated[0, encoded["input_ids"].shape[1] :]
            responses.append(tokenizer.decode(continuation, skip_special_tokens=True).strip())
    result = verify_response_batch(
        responses,
        str(fingerprint["target_response"]),
        embedder,
        float(settings["similarity_threshold"]),
        int(settings["required_passes"]),
    )
    return {
        "fingerprint_pair_id": fingerprint["fingerprint_pair_id"],
        "prompt": prompt,
        "target_response": fingerprint["target_response"],
        "responses": responses,
        **result,
    }
