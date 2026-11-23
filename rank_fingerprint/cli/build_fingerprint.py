from __future__ import annotations

from rank_fingerprint.config import resolve_path
from rank_fingerprint.construction import build_fingerprint_set
from rank_fingerprint.io import write_jsonl
from rank_fingerprint.modeling import load_model_and_tokenizer
from .common import parse_config


def main() -> None:
    _, config = parse_config("Build and replicate the configured fingerprint pairs.")
    model, tokenizer = load_model_and_tokenizer(config, training=False)
    rows = build_fingerprint_set(model, tokenizer, config["fingerprint"], int(config["seed"]))
    output = write_jsonl(resolve_path(config, config["paths"]["fingerprint_set_jsonl"]), rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
