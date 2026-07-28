from __future__ import annotations

import argparse
import json
from pathlib import Path

from poker_pipeline.prepare import PrepareOptions, prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream selected PHH/PHHS hands into PokerGPT binaries.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=320)
    parser.add_argument("--max-member-mib", type=float, default=64.0)
    parser.add_argument("--max-members", type=int)
    parser.add_argument("--audit-samples", type=int, default=20)
    parser.add_argument(
        "--hero-player-name",
        help="Write only the named player's complete trajectory (for example, Pluribus).",
    )
    parser.add_argument(
        "--dataset-identity",
        help="Stable identity for a derived dataset; defaults to the Pluribus hero-only v1 identity.",
    )
    args = parser.parse_args()
    if args.block_size < 64:
        parser.error("--block-size must be at least 64")
    options = PrepareOptions(
        block_size=args.block_size,
        max_member_bytes=int(args.max_member_mib * 1024 * 1024),
        max_members=args.max_members,
        audit_samples=args.audit_samples,
        hero_player_name=args.hero_player_name,
        dataset_identity=args.dataset_identity,
    )
    print(
        json.dumps(
            prepare_dataset(args.archive, args.selection, args.output_dir, options),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
