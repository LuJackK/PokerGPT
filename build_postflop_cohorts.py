from __future__ import annotations

import argparse
import json
from pathlib import Path

from poker_pipeline.cohorts import build_postflop_cohorts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic 40%, 50%, and postflop-actor-only training "
            "cohorts from prepared binaries"
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/processed"),
        help="validated natural v0.8.1 artifacts",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed"),
        help="parent directory for the three derived datasets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = build_postflop_cohorts(args.source_dir, args.output_root)
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
