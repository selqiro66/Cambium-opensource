from __future__ import annotations

import argparse

from rank_fingerprint.config import load_config


def config_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/cambium_example.yaml")
    return parser


def parse_config(description: str):
    args = config_parser(description).parse_args()
    return args, load_config(args.config)
