from __future__ import annotations

import argparse
import json
from pathlib import Path

from poker_pipeline.split_experiments import build_grouped_split_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic session-grouped cross-validation selections while "
            "keeping the existing test groups locked."
        )
    )
    parser.add_argument("selection", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", default="pokergpt-v081-session-cv-v1")
    args = parser.parse_args()
    manifest = build_grouped_split_experiment(
        args.selection,
        args.output_dir,
        fold_count=args.folds,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
