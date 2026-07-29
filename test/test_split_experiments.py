from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from poker_pipeline.io_utils import read_jsonl
from poker_pipeline.split_experiments import (
    allocate_grouped_folds,
    build_grouped_split_experiment,
)


class SplitExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.root = Path(self.temporary.name)
        self.selection = self.root / "selection.jsonl"
        rows = []
        for group, size, split in (
            ("session-a", 5, "train"),
            ("session-b", 4, "train"),
            ("session-c", 3, "val"),
            ("session-d", 2, "val"),
            ("session-e", 1, "train"),
            ("frozen-test", 2, "test"),
        ):
            for hand in range(size):
                rows.append(
                    {
                        "member": f"data/pluribus/{group}/{hand}.phh",
                        "source_folder": "pluribus",
                        "selected_player_counts": [6],
                        "split_group": f"data/pluribus/{group}",
                        "split": split,
                    }
                )
        self.rows = rows
        self.selection.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_allocator_is_deterministic_and_covers_pool_once(self) -> None:
        first, locked = allocate_grouped_folds(
            self.rows, fold_count=3, seed="fixture"
        )
        second, second_locked = allocate_grouped_folds(
            self.rows, fold_count=3, seed="fixture"
        )
        self.assertEqual(first, second)
        self.assertEqual(locked, second_locked)
        self.assertEqual(locked, {"data/pluribus/frozen-test"})
        pool = {
            row["split_group"] for row in self.rows if row["split"] != "test"
        }
        self.assertEqual(set().union(*first), pool)
        occurrences = {
            group: sum(group in fold for fold in first) for group in pool
        }
        self.assertEqual(set(occurrences.values()), {1})

    def test_builder_preserves_locked_test_and_group_isolation(self) -> None:
        output = self.root / "experiment"
        manifest = build_grouped_split_experiment(
            self.selection, output, fold_count=3, seed="fixture"
        )
        self.assertEqual(manifest["locked_hands"], 2)
        self.assertEqual(manifest["pool_hands"], 15)
        self.assertEqual(manifest["locked_session_groups"], ["data/pluribus/frozen-test"])
        frozen_original = [
            row for row in self.rows if row["split_group"] == "data/pluribus/frozen-test"
        ]
        validation_groups: set[str] = set()
        for fold in manifest["folds"]:
            rows = list(read_jsonl(Path(fold["selection"])))
            frozen_written = [
                row
                for row in rows
                if row["split_group"] == "data/pluribus/frozen-test"
            ]
            self.assertEqual(frozen_written, frozen_original)
            groups_by_split = {
                split: {
                    row["split_group"] for row in rows if row["split"] == split
                }
                for split in ("train", "val", "test")
            }
            self.assertFalse(groups_by_split["train"] & groups_by_split["val"])
            self.assertFalse(groups_by_split["train"] & groups_by_split["test"])
            self.assertFalse(groups_by_split["val"] & groups_by_split["test"])
            self.assertFalse(validation_groups & groups_by_split["val"])
            validation_groups.update(groups_by_split["val"])
        pool_groups = {
            row["split_group"] for row in self.rows if row["split"] != "test"
        }
        self.assertEqual(validation_groups, pool_groups)

    def test_rejects_group_that_crosses_input_splits(self) -> None:
        rows = [dict(row) for row in self.rows]
        rows[1]["split"] = "val"
        with self.assertRaisesRegex(ValueError, "crosses input splits"):
            allocate_grouped_folds(rows, fold_count=3)

    def test_refuses_to_overwrite_nonempty_output(self) -> None:
        output = self.root / "experiment"
        output.mkdir()
        (output / "keep.txt").write_text("user data", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            build_grouped_split_experiment(
                self.selection, output, fold_count=3, seed="fixture"
            )


if __name__ == "__main__":
    unittest.main()
