"""Deterministic session-grouped split experiments with a locked test split."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io_utils import read_jsonl, stable_fraction, write_jsonl_atomic


SPLIT_EXPERIMENT_FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _values_sha256(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _group_name(row: Mapping[str, Any]) -> str:
    group = row.get("split_group", row.get("member"))
    if not isinstance(group, str) or not group:
        raise ValueError("every selection row must have a nonempty split_group or member")
    return group


def allocate_grouped_folds(
    rows: Sequence[Mapping[str, Any]],
    *,
    fold_count: int = 5,
    seed: str = "pokergpt-v081-session-cv-v1",
    locked_split: str = "test",
    pool_splits: Sequence[str] = ("train", "val"),
) -> tuple[tuple[frozenset[str], ...], frozenset[str]]:
    """Allocate non-test groups once each to balanced validation folds.

    Groups are ordered largest-first and assigned to the fold with the fewest
    hands, then the fewest groups. Stable hashes break all ties.
    """

    if fold_count < 2:
        raise ValueError("fold_count must be at least 2")
    if not rows:
        raise ValueError("selection is empty")
    if not seed:
        raise ValueError("seed must be nonempty")
    allowed_splits = {*pool_splits, locked_split}
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    members: set[str] = set()
    group_splits: dict[str, str] = {}
    for row in rows:
        member = row.get("member")
        if not isinstance(member, str) or not member:
            raise ValueError("every selection row must have a nonempty member")
        if member in members:
            raise ValueError(f"selection contains duplicate member {member!r}")
        members.add(member)
        split = row.get("split")
        if split not in allowed_splits:
            raise ValueError(f"selection row has unsupported split {split!r}")
        group = _group_name(row)
        previous_split = group_splits.setdefault(group, str(split))
        if previous_split != split:
            raise ValueError(f"split group {group!r} crosses input splits")
        grouped.setdefault(group, []).append(row)

    locked_groups = frozenset(
        group for group, split in group_splits.items() if split == locked_split
    )
    pool_groups = [group for group in grouped if group not in locked_groups]
    if len(pool_groups) < fold_count:
        raise ValueError(
            f"fold_count={fold_count} exceeds the {len(pool_groups)} available pool groups"
        )

    ordered_groups = sorted(
        pool_groups,
        key=lambda group: (
            -len(grouped[group]),
            stable_fraction(group, f"{seed}:group-order"),
            group,
        ),
    )
    assignments: list[set[str]] = [set() for _ in range(fold_count)]
    hand_counts = [0] * fold_count
    for group in ordered_groups:
        fold = min(
            range(fold_count),
            key=lambda index: (
                hand_counts[index],
                len(assignments[index]),
                stable_fraction(f"{index}:{group}", f"{seed}:fold-tie"),
                index,
            ),
        )
        assignments[fold].add(group)
        hand_counts[fold] += len(grouped[group])

    folds = tuple(frozenset(groups) for groups in assignments)
    validation_union = frozenset().union(*folds)
    if validation_union != frozenset(pool_groups):
        raise AssertionError("fold allocation did not cover every pool group")
    for left in range(fold_count):
        for right in range(left + 1, fold_count):
            if folds[left].intersection(folds[right]):
                raise AssertionError("validation folds overlap")
    return folds, locked_groups


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(dict(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def build_grouped_split_experiment(
    selection_path: str | Path,
    output_dir: str | Path,
    *,
    fold_count: int = 5,
    seed: str = "pokergpt-v081-session-cv-v1",
    locked_split: str = "test",
    pool_splits: Sequence[str] = ("train", "val"),
) -> dict[str, Any]:
    """Write one selection per grouped fold and a root audit manifest."""

    selection_path = Path(selection_path)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"split experiment output directory is not empty: {output_dir}")
    rows = list(read_jsonl(selection_path))
    folds, locked_groups = allocate_grouped_folds(
        rows,
        fold_count=fold_count,
        seed=seed,
        locked_split=locked_split,
        pool_splits=pool_splits,
    )
    grouped_counts = Counter(_group_name(row) for row in rows)
    locked_members = {
        str(row["member"]) for row in rows if _group_name(row) in locked_groups
    }
    pool_groups = frozenset(grouped_counts).difference(locked_groups)
    fold_records: list[dict[str, Any]] = []

    for fold_index, validation_groups in enumerate(folds, start=1):
        fold_dir = output_dir / f"fold-{fold_index}"
        fold_selection = fold_dir / "selection.jsonl"
        output_rows: list[dict[str, Any]] = []
        split_counts: Counter[str] = Counter()
        split_groups: dict[str, set[str]] = {
            "train": set(),
            "val": set(),
            locked_split: set(),
        }
        for original in rows:
            group = _group_name(original)
            row = dict(original)
            if group in locked_groups:
                if row.get("split") != locked_split:
                    raise AssertionError("locked group changed split")
                if row != original:
                    raise AssertionError("locked row was mutated")
            elif group in validation_groups:
                row["split"] = "val"
            else:
                row["split"] = "train"
            split = str(row["split"])
            split_counts[split] += 1
            split_groups[split].add(group)
            output_rows.append(row)

        write_jsonl_atomic(fold_selection, output_rows)
        written_rows = list(read_jsonl(fold_selection))
        written_locked = {
            str(row["member"])
            for row in written_rows
            if _group_name(row) in locked_groups
        }
        if written_locked != locked_members:
            raise AssertionError("locked test membership changed")
        if any(
            row.get("split") != locked_split
            for row in written_rows
            if _group_name(row) in locked_groups
        ):
            raise AssertionError("locked test assignment changed")
        overlaps = {
            "train-val": sorted(split_groups["train"] & split_groups["val"]),
            f"train-{locked_split}": sorted(
                split_groups["train"] & split_groups[locked_split]
            ),
            f"val-{locked_split}": sorted(
                split_groups["val"] & split_groups[locked_split]
            ),
        }
        if any(overlaps.values()):
            raise AssertionError(f"fold contains split-group leakage: {overlaps}")
        fold_record = {
            "fold": fold_index,
            "selection": fold_selection.resolve().as_posix(),
            "selection_sha256": _sha256(fold_selection),
            "hands": dict(sorted(split_counts.items())),
            "session_groups": {
                split: len(groups) for split, groups in split_groups.items()
            },
            "validation_groups": sorted(validation_groups),
            "validation_groups_sha256": _values_sha256(validation_groups),
            "split_group_overlap": {key: len(value) for key, value in overlaps.items()},
        }
        _write_json_atomic(fold_dir / "summary.json", fold_record)
        fold_records.append(fold_record)

    validation_occurrences = Counter(
        group for validation_groups in folds for group in validation_groups
    )
    invalid_coverage = {
        group: validation_occurrences[group]
        for group in sorted(pool_groups)
        if validation_occurrences[group] != 1
    }
    if invalid_coverage:
        raise AssertionError(f"pool validation coverage is invalid: {invalid_coverage}")
    manifest = {
        "format_version": SPLIT_EXPERIMENT_FORMAT_VERSION,
        "experiment_id": seed,
        "protocol": "session_grouped_cross_validation_with_locked_test",
        "input_selection": selection_path.resolve().as_posix(),
        "input_selection_sha256": _sha256(selection_path),
        "fold_count": fold_count,
        "pool_splits": list(pool_splits),
        "pool_hands": sum(
            count for group, count in grouped_counts.items() if group in pool_groups
        ),
        "pool_session_groups": len(pool_groups),
        "locked_split": locked_split,
        "locked_hands": len(locked_members),
        "locked_session_groups": sorted(locked_groups),
        "locked_session_groups_sha256": _values_sha256(locked_groups),
        "locked_members_sha256": _values_sha256(locked_members),
        "allocation": (
            "largest session first; assign to the fold with the fewest hands, "
            "then fewest groups; stable SHA-256 tie breaks"
        ),
        "validation_coverage": {
            "expected_occurrences_per_pool_group": 1,
            "invalid_groups": invalid_coverage,
        },
        "folds": fold_records,
    }
    _write_json_atomic(output_dir / "manifest.json", manifest)
    return manifest
