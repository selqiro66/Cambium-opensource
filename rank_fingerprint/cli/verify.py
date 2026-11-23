from __future__ import annotations

import copy
import json

from rank_fingerprint.config import resolve_path
from rank_fingerprint.io import read_jsonl
from rank_fingerprint.modeling import load_model_and_tokenizer
from rank_fingerprint.references import SentenceTransformerEmbedder
from rank_fingerprint.verification import query_fingerprint_pair, unique_fingerprint_pairs
from .common import parse_config


def main() -> None:
    _, config = parse_config("Verify a model with repeated black-box fingerprint queries.")
    paths = config["paths"]
    settings = config["verification"]
    model_config = copy.deepcopy(config)
    model_config["model"]["name_or_path"] = str(
        resolve_path(config, settings["model_path"])
    )
    model, tokenizer = load_model_and_tokenizer(model_config, training=False)
    fingerprints = unique_fingerprint_pairs(
        read_jsonl(resolve_path(config, paths["fingerprint_set_jsonl"]))
    )
    embedder = SentenceTransformerEmbedder(settings["embedding_model"])
    pair_results = [
        query_fingerprint_pair(model, tokenizer, pair, embedder, settings)
        for pair in fingerprints
    ]
    report = {
        # Equation (9) verifies one secret fingerprint prompt at a time. With
        # multiple owner pairs, any pair satisfying that rule verifies ownership.
        "verified": any(result["verified"] for result in pair_results),
        "similarity_threshold": float(settings["similarity_threshold"]),
        "required_passes": int(settings["required_passes"]),
        "queries_per_pair": int(settings["queries_per_pair"]),
        "pairs": pair_results,
    }
    output = resolve_path(config, paths["verification_report_json"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Ownership verified: {report['verified']}. Report: {output}")


if __name__ == "__main__":
    main()
