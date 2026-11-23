from __future__ import annotations

from rank_fingerprint.config import resolve_path
from rank_fingerprint.modeling import merge_adapter
from .common import parse_config


def main() -> None:
    _, config = parse_config("Merge the trained adapter into a fingerprinted model.")
    paths = config["paths"]
    adapter = resolve_path(config, paths["lora_output_dir"])
    output = resolve_path(config, paths["merged_model_dir"])
    merge_adapter(config, adapter, output)
    print(f"Saved fingerprinted model to {output}")


if __name__ == "__main__":
    main()
