from __future__ import annotations

from rank_fingerprint.config import resolve_path
from rank_fingerprint.construction import validate_fingerprint_set
from rank_fingerprint.io import read_jsonl
from .common import parse_config


def main() -> None:
    _, config = parse_config("Validate generated release artifacts.")
    paths = config["paths"]
    fingerprints = read_jsonl(resolve_path(config, paths["fingerprint_set_jsonl"]))
    validate_fingerprint_set(fingerprints, config["fingerprint"])
    references = read_jsonl(resolve_path(config, paths["task_reference_jsonl"]))
    pair_count = int(config["fingerprint"]["num_unique_pairs"])
    expected_per_pair = int(config["reference_selection"]["target_count"])
    expected = pair_count * expected_per_pair
    unique = {(row["fingerprint_pair_id"], row["id"]) for row in references}
    if len(references) != expected or len(unique) != expected:
        raise ValueError(f"Expected {expected_per_pair} unique task references per pair.")
    print(f"OK: {len(fingerprints)} fingerprint rows and {len(references)} task references.")


if __name__ == "__main__":
    main()
