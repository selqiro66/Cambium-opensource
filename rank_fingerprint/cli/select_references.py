from __future__ import annotations

from rank_fingerprint.config import resolve_path
from rank_fingerprint.io import read_jsonl, write_jsonl
from rank_fingerprint.references import SentenceTransformerEmbedder, select_task_references
from .common import parse_config


def main() -> None:
    _, config = parse_config("Select the Top-K task references for each fingerprint pair.")
    paths = config["paths"]
    settings = config["reference_selection"]
    tasks = read_jsonl(resolve_path(config, paths["c4_train_jsonl"]))
    fingerprints = read_jsonl(resolve_path(config, paths["fingerprint_set_jsonl"]))
    rows = select_task_references(
        tasks,
        fingerprints,
        SentenceTransformerEmbedder(settings["embedding_model"]),
        int(settings["target_count"]),
    )
    output = write_jsonl(resolve_path(config, paths["task_reference_jsonl"]), rows)
    print(f"Wrote {len(rows)} references ({settings['target_count']} per pair) to {output}")


if __name__ == "__main__":
    main()
