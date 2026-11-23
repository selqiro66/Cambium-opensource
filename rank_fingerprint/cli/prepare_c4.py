from __future__ import annotations

from itertools import islice

from datasets import load_dataset

from rank_fingerprint.config import resolve_path
from rank_fingerprint.io import write_jsonl
from .common import config_parser


def main() -> None:
    parser = config_parser("Stream small C4 train/validation JSONL files.")
    parser.add_argument("--train-count", type=int, default=5000)
    parser.add_argument("--valid-count", type=int, default=500)
    parser.add_argument("--dataset", default="allenai/c4")
    parser.add_argument("--subset", default="en")
    args = parser.parse_args()
    from rank_fingerprint.config import load_config

    config = load_config(args.config)
    train = load_dataset(args.dataset, args.subset, split="train", streaming=True)
    valid = load_dataset(args.dataset, args.subset, split="validation", streaming=True)
    train_rows = ({"id": f"c4_train_{i:06d}", "text": row["text"]} for i, row in enumerate(islice(train, args.train_count)))
    valid_rows = ({"id": f"c4_valid_{i:06d}", "text": row["text"]} for i, row in enumerate(islice(valid, args.valid_count)))
    write_jsonl(resolve_path(config, config["paths"]["c4_train_jsonl"]), train_rows)
    write_jsonl(resolve_path(config, config["paths"]["c4_valid_jsonl"]), valid_rows)
    print(f"Wrote {args.train_count} train and {args.valid_count} validation rows.")


if __name__ == "__main__":
    main()
