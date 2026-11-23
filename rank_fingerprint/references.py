from __future__ import annotations

from typing import Dict, List, Protocol, Sequence

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class Embedder(Protocol):
    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=True,
            )
        )


def row_text(row: Dict) -> str:
    if "text" in row:
        return str(row["text"])
    response = row.get("response") or row.get("target_response") or ""
    return f"Prompt: {row.get('prompt', '')}\nResponse: {response}"


def normalize_task_rows(rows: Sequence[Dict]) -> List[Dict]:
    normalized: List[Dict] = []
    for index, row in enumerate(rows):
        if "text" in row:
            normalized.append(
                {"id": row.get("id", f"c4_{index:06d}"), "prompt": "", "response": row["text"]}
            )
        else:
            normalized.append(
                {
                    **row,
                    "id": row.get("id", f"task_{index:06d}"),
                    "prompt": row.get("prompt", ""),
                    "response": row.get("response") or row.get("target_response") or "",
                }
            )
    return normalized


def select_task_references(
    task_rows: Sequence[Dict],
    fingerprint_rows: Sequence[Dict],
    embedder: Embedder,
    target_count: int,
) -> List[Dict]:
    tasks = normalize_task_rows(task_rows)
    if len(tasks) < target_count:
        raise ValueError(f"Need at least {target_count} task rows, got {len(tasks)}.")
    task_embeddings = embedder.encode([row_text(row) for row in tasks])
    unique_pairs: Dict[str, Dict] = {}
    for row in fingerprint_rows:
        pair_id = str(row["fingerprint_pair_id"])
        unique_pairs.setdefault(pair_id, row)
    selected: List[Dict] = []
    for pair_id, fingerprint in sorted(unique_pairs.items()):
        query = {
            "prompt": fingerprint["prompt"],
            "response": fingerprint["natural_response"],
        }
        query_embedding = embedder.encode([row_text(query)])
        similarities = cosine_similarity(query_embedding, task_embeddings)[0]
        selected_indices = np.argsort(-similarities, kind="stable")[:target_count]
        for rank, index in enumerate(selected_indices, start=1):
            row = dict(tasks[int(index)])
            row["fingerprint_pair_id"] = pair_id
            row["_reference_similarity"] = float(similarities[int(index)])
            row["_reference_rank"] = rank
            selected.append(row)
    expected = target_count * len(unique_pairs)
    unique = {(row["fingerprint_pair_id"], row["id"]) for row in selected}
    if len(selected) != expected or len(unique) != expected:
        raise RuntimeError("Top-K reference retrieval did not produce the expected rows.")
    return selected
