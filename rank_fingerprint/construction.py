from __future__ import annotations

import copy
import random
import string
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

import torch


def _valid_piece(piece: str) -> bool:
    if not piece or piece.isspace() or "\ufffd" in piece:
        return False
    # Reject punctuation anywhere in a token, including mixed pieces such as
    # "word,". Unicode categories cover both ASCII and non-ASCII punctuation.
    if any(char in string.punctuation or unicodedata.category(char).startswith("P") for char in piece):
        return False
    cleaned = piece.replace("\n", " ").replace("\t", " ").strip()
    return bool(cleaned) and not any(ord(char) < 32 for char in cleaned)


def _special_ids(tokenizer) -> set[int]:
    ids = {int(token_id) for token_id in (getattr(tokenizer, "all_special_ids", []) or [])}
    for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
        token_id = getattr(tokenizer, name, None)
        if token_id is not None:
            ids.add(int(token_id))
    return ids


def select_ranked_token(
    probabilities: torch.Tensor,
    tokenizer,
    rank_min: int,
    rank_max: int,
    forbidden_ids: Sequence[int],
    rng: random.Random,
) -> Tuple[int, float, int]:
    if rank_min < 1 or rank_max < rank_min:
        raise ValueError(f"Invalid rank window {rank_min}..{rank_max}.")
    sorted_probabilities, sorted_ids = torch.sort(probabilities, descending=True)
    if rank_max > sorted_ids.numel():
        raise ValueError(f"Rank {rank_max} exceeds vocabulary size {sorted_ids.numel()}.")

    excluded = _special_ids(tokenizer) | {int(value) for value in forbidden_ids[-2:]}
    candidates: List[Tuple[int, float, int]] = []
    for rank in range(rank_min, rank_max + 1):
        token_id = int(sorted_ids[rank - 1].item())
        if token_id in excluded:
            continue
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        if _valid_piece(piece):
            candidates.append(
                (token_id, float(sorted_probabilities[rank - 1].item()), rank)
            )
    if not candidates:
        raise ValueError(f"No valid token found in rank window {rank_min}..{rank_max}.")
    return candidates[rng.randrange(len(candidates))]


def select_greedy_token(probabilities: torch.Tensor, tokenizer) -> Tuple[int, float, int]:
    """Select the highest-probability valid non-special token."""
    sorted_probabilities, sorted_ids = torch.sort(probabilities, descending=True)
    excluded = _special_ids(tokenizer)
    for offset, token_id_tensor in enumerate(sorted_ids):
        token_id = int(token_id_tensor.item())
        if token_id in excluded:
            continue
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        if _valid_piece(piece):
            return token_id, float(sorted_probabilities[offset].item()), offset + 1
    raise ValueError("No valid greedy token was found.")


def _model_inputs(tokenizer, prompt: str, device: torch.device) -> Dict[str, torch.Tensor]:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    if hasattr(encoded, "to"):
        encoded = encoded.to(device)
    return {key: value.to(device) for key, value in dict(encoded).items()}


@torch.no_grad()
def generate_fingerprint_pair(
    model,
    tokenizer,
    prompt: str,
    fingerprint_config: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    rank_min = int(fingerprint_config["candidate_rank_min"])
    rank_max = int(fingerprint_config["candidate_rank_max"])
    rng = random.Random(seed)
    target_length = rng.randint(
        int(fingerprint_config["min_response_tokens"]),
        int(fingerprint_config["max_response_tokens"]),
    )

    device = next(model.parameters()).device
    encoded = _model_inputs(tokenizer, prompt, device)
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
    natural_ids: List[int] = []
    natural_input_ids = input_ids.clone()
    natural_attention_mask = attention_mask.clone()
    model.eval()
    for _ in range(target_length):
        outputs = model(
            input_ids=natural_input_ids,
            attention_mask=natural_attention_mask,
            use_cache=False,
        )
        probabilities = torch.softmax(outputs.logits[:, -1, :].float(), dim=-1)[0]
        token_id, _, _ = select_greedy_token(probabilities, tokenizer)
        natural_ids.append(token_id)
        next_id = torch.tensor([[token_id]], dtype=input_ids.dtype, device=device)
        natural_input_ids = torch.cat([natural_input_ids, next_id], dim=1)
        natural_attention_mask = torch.cat(
            [natural_attention_mask, torch.ones_like(next_id)], dim=1
        )

    target_ids: List[int] = []
    token_probabilities: List[float] = []
    token_ranks: List[int] = []

    for position in range(target_length):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        probabilities = torch.softmax(outputs.logits[:, -1, :].float(), dim=-1)[0]
        if position == 0:
            token_id = natural_ids[0]
            probability = float(probabilities[token_id].item())
            rank = int((probabilities > probabilities[token_id]).sum().item()) + 1
        else:
            token_id, probability, rank = select_ranked_token(
                probabilities,
                tokenizer,
                rank_min,
                rank_max,
                target_ids,
                rng,
            )
        target_ids.append(token_id)
        token_probabilities.append(probability)
        token_ranks.append(rank)
        next_id = torch.tensor([[token_id]], dtype=input_ids.dtype, device=device)
        input_ids = torch.cat([input_ids, next_id], dim=1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_id)], dim=1)

    target_response = tokenizer.decode(target_ids, skip_special_tokens=True).strip()
    natural_response = tokenizer.decode(natural_ids, skip_special_tokens=True).strip()
    if not target_response:
        raise ValueError("The selected fingerprint response decoded to an empty string.")
    return {
        "prompt": prompt,
        "natural_response": natural_response,
        "natural_tokens": natural_ids,
        "target_response": target_response,
        "target_tokens": target_ids,
        "token_probabilities": token_probabilities,
        "token_ranks": token_ranks,
        "rank_window": [rank_min, rank_max],
        "first_token_strategy": "greedy",
        "prompt_mode": "secret_only",
    }


def build_fingerprint_set(
    model,
    tokenizer,
    fingerprint_config: Dict[str, Any],
    seed: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    secret_keys = [str(value) for value in fingerprint_config["secret_keys"]]
    repetitions = int(fingerprint_config["replications_per_pair"])
    for pair_index, prompt in enumerate(secret_keys):
        pair_id = f"pair_{pair_index + 1:02d}"
        pair = generate_fingerprint_pair(
            model, tokenizer, prompt, fingerprint_config, seed + pair_index
        )
        pair["fingerprint_pair_id"] = pair_id
        for repetition in range(repetitions):
            row = copy.deepcopy(pair)
            row["id"] = f"{pair_id}_rep_{repetition + 1:03d}"
            rows.append(row)
    validate_fingerprint_set(rows, fingerprint_config)
    return rows


def validate_fingerprint_set(rows: Sequence[Dict], fingerprint_config: Dict[str, Any]) -> None:
    pair_count = int(fingerprint_config["num_unique_pairs"])
    repetitions = int(fingerprint_config["replications_per_pair"])
    expected_count = pair_count * repetitions
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} fingerprint rows, got {len(rows)}.")
    grouped: Dict[str, List[Dict]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("fingerprint_pair_id", "")), []).append(row)
    if len(grouped) != pair_count:
        raise ValueError(f"Expected {pair_count} unique fingerprint pairs.")
    expected_prompts = set(map(str, fingerprint_config["secret_keys"]))
    if {row["prompt"] for row in rows} != expected_prompts:
        raise ValueError("Fingerprint prompts do not match fingerprint.secret_keys.")
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != repetitions:
            raise ValueError(f"{pair_id} must contain exactly {repetitions} replications.")
        if len({row["target_response"] for row in pair_rows}) != 1:
            raise ValueError(f"{pair_id} does not repeat one target response.")
        if len({tuple(row["target_tokens"]) for row in pair_rows}) != 1:
            raise ValueError(f"{pair_id} does not repeat one target token sequence.")
        if len({row["natural_response"] for row in pair_rows}) != 1:
            raise ValueError(f"{pair_id} does not repeat one natural response.")
    if len({row.get("id") for row in rows}) != expected_count:
        raise ValueError("Fingerprint row IDs must be unique.")
    rank_min = int(fingerprint_config["candidate_rank_min"])
    rank_max = int(fingerprint_config["candidate_rank_max"])
    for row in rows:
        if row.get("prompt_mode") != "secret_only":
            raise ValueError("Fingerprint rows must record secret_only prompt mode.")
        if row.get("first_token_strategy") != "greedy":
            raise ValueError("Fingerprint rows must record greedy first-token selection.")
        if not row.get("natural_response") or not row.get("natural_tokens"):
            raise ValueError("Fingerprint rows must include the clean model's natural response.")
        tokens = row["target_tokens"]
        ranks = row["token_ranks"]
        if not int(fingerprint_config["min_response_tokens"]) <= len(tokens) <= int(
            fingerprint_config["max_response_tokens"]
        ):
            raise ValueError("Fingerprint response length is outside the configured range.")
        if len(tokens) != len(ranks):
            raise ValueError("Fingerprint token and rank metadata lengths differ.")
        if int(ranks[0]) < 1:
            raise ValueError("The greedy first token has an invalid rank.")
        if int(tokens[0]) != int(row["natural_tokens"][0]):
            raise ValueError("The first target token must equal the first natural-response token.")
        if not all(rank_min <= int(rank) <= rank_max for rank in ranks[1:]):
            raise ValueError("Every response token after the first must satisfy the rank window.")
