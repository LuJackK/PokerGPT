from __future__ import annotations

import pickle
import struct
import tempfile
import unittest
from pathlib import Path

from poker_pipeline.cohorts import (
    POSTFLOP_ENRICHMENT_SPECS,
    build_postflop_cohorts,
    validate_postflop_cohort,
)


def _write_split(root: Path, split: str, trajectories: list[tuple[list[int], list[int]]]) -> None:
    tokens: list[int] = []
    masks: list[int] = []
    offsets: list[int] = []
    for trajectory_tokens, trajectory_masks in trajectories:
        offsets.append(len(tokens))
        tokens.extend(trajectory_tokens)
        masks.extend(trajectory_masks)
    (root / f"{split}.bin").write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
    (root / f"{split}_loss_mask.bin").write_bytes(bytes(masks))
    (root / f"{split}.idx").write_bytes(
        struct.pack(f"<{len(offsets)}Q", *offsets)
    )


class PostflopCohortTests(unittest.TestCase):
    def test_builds_nested_aligned_cohorts_without_test_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            outputs = root / "outputs"
            source.mkdir()
            meta = {
                "version": "test",
                "format": "test-format",
                "dataset_identity": "natural",
                "vocab_size": 8,
                "pad_token_id": 0,
                "block_size": 16,
                "stoi": {
                    "<PAD>": 0,
                    "CURRENT_BOARD": 1,
                    "ACTION_FOLD": 2,
                    "ACTION_PASSIVE": 3,
                    "ACTION_ALL_IN": 4,
                },
                "decision_tokens": [
                    "ACTION_FOLD",
                    "ACTION_PASSIVE",
                    "ACTION_ALL_IN",
                ],
                "decision_token_ids": [2, 3, 4],
            }
            with (source / "meta.pkl").open("wb") as handle:
                pickle.dump(meta, handle)
            train = [
                ([7, 1, 2, 1, 3, 7], [0, 0, 1, 0, 1, 0]),
                ([7, 2, 1, 3, 7], [0, 1, 0, 1, 0]),
                ([7, 2, 7], [0, 1, 0]),
                ([7, 2, 3, 7], [0, 1, 1, 0]),
                ([7, 4, 7], [0, 1, 0]),
                ([7, 3, 7], [0, 1, 0]),
            ]
            validation = [([7, 1, 2, 7], [0, 0, 1, 0])]
            _write_split(source, "train", train)
            _write_split(source, "val", validation)

            reports = build_postflop_cohorts(source, outputs)
            self.assertEqual(len(reports), 3)
            selected_sets: dict[str, set[int]] = {}
            for spec in POSTFLOP_ENRICHMENT_SPECS:
                cohort = outputs / spec.dataset_identity
                report = validate_postflop_cohort(source, cohort)
                self.assertTrue(report["valid"], report["errors"])
                self.assertFalse((cohort / "test.bin").exists())
                raw = (cohort / "train_source_indexes.bin").read_bytes()
                selected_sets[spec.name] = {
                    value[0] for value in struct.iter_unpack("<I", raw)
                }
            self.assertTrue(
                selected_sets["extreme"].issubset(selected_sets["50"])
            )
            self.assertTrue(selected_sets["50"].issubset(selected_sets["40"]))
            self.assertEqual(selected_sets["extreme"], {0, 1})


if __name__ == "__main__":
    unittest.main()
