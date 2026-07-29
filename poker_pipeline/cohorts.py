"""Deterministic complete-trajectory cohorts derived from prepared artifacts.

The postflop enrichment experiments operate only on the training split.  They
retain every trajectory in which the hero makes at least one postflop decision,
then add a stable, nested prefix of preflop-only trajectories until the desired
postflop-decision share is reached.  Validation remains the natural split.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import struct
import tempfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

from poker_model.checkpoint import dataset_fingerprint


COHORT_FORMAT_VERSION = 1
SELECTION_SEED = "pokergpt-postflop-enrichment-v1"


@dataclass(frozen=True)
class PostflopCohortSpec:
    name: str
    dataset_identity: str
    target_postflop_share: Decimal | None


POSTFLOP_ENRICHMENT_SPECS = (
    PostflopCohortSpec(
        "40",
        "pluribus_6max_100bb_postflop_enriched_40_v1",
        Decimal("0.40"),
    ),
    PostflopCohortSpec(
        "50",
        "pluribus_6max_100bb_postflop_enriched_50_v1",
        Decimal("0.50"),
    ),
    PostflopCohortSpec(
        "extreme",
        "pluribus_6max_100bb_postflop_actor_only_v1",
        None,
    ),
)


@dataclass(frozen=True)
class TrajectoryRecord:
    source_index: int
    token_start: int
    token_end: int
    decision_count: int
    postflop_decision_count: int
    stable_key: str

    @property
    def has_postflop_decision(self) -> bool:
        return self.postflop_decision_count > 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_offsets(path: Path, token_count: int) -> tuple[int, ...]:
    raw = path.read_bytes()
    if len(raw) % 8:
        raise ValueError(f"{path} is not aligned to uint64 entries")
    offsets = tuple(value[0] for value in struct.iter_unpack("<Q", raw))
    if not offsets:
        raise ValueError(f"{path} contains no trajectories")
    if offsets[0] != 0:
        raise ValueError(f"{path} does not begin at token offset zero")
    if any(left >= right for left, right in zip(offsets, offsets[1:])):
        raise ValueError(f"{path} offsets are not strictly increasing")
    if offsets[-1] >= token_count:
        raise ValueError(f"{path} contains an offset outside the token file")
    return offsets


def scan_training_trajectories(
    source_dir: str | Path,
) -> tuple[list[TrajectoryRecord], bytes, bytes, dict[str, Any]]:
    """Read compact prepared artifacts and derive per-trajectory street counts."""

    source_dir = Path(source_dir)
    with (source_dir / "meta.pkl").open("rb") as handle:
        meta = pickle.load(handle)
    if not isinstance(meta, dict):
        raise ValueError("meta.pkl root must be a dictionary")
    try:
        current_board_id = int(meta["stoi"]["CURRENT_BOARD"])
        decision_ids = {int(value) for value in meta["decision_token_ids"]}
    except KeyError as exc:
        raise ValueError(f"meta.pkl is missing the cohort marker {exc.args[0]!r}") from exc

    token_bytes = (source_dir / "train.bin").read_bytes()
    mask_bytes = (source_dir / "train_loss_mask.bin").read_bytes()
    if len(token_bytes) % 2:
        raise ValueError("train.bin has an odd byte length")
    token_count = len(token_bytes) // 2
    if len(mask_bytes) != token_count:
        raise ValueError("training token and loss-mask files are misaligned")
    offsets = _read_offsets(source_dir / "train.idx", token_count)
    ends = offsets[1:] + (token_count,)
    source_digest = dataset_fingerprint(source_dir, ("train", "val"))["digest"]

    records: list[TrajectoryRecord] = []
    for source_index, (start, end) in enumerate(zip(offsets, ends)):
        mask = mask_bytes[start:end]
        if any(bit not in (0, 1) for bit in mask):
            raise ValueError(f"trajectory {source_index} has a non-binary loss mask")
        token_slice = token_bytes[start * 2 : end * 2]
        ids = tuple(value[0] for value in struct.iter_unpack("<H", token_slice))
        supervised_ids = {token for token, bit in zip(ids, mask) if bit}
        if not supervised_ids or not supervised_ids.issubset(decision_ids):
            raise ValueError(
                f"trajectory {source_index} has missing or invalid supervised targets"
            )
        decisions = sum(mask)
        postflop = ids.count(current_board_id)
        if postflop > decisions:
            raise ValueError(
                f"trajectory {source_index} has more CURRENT_BOARD markers than decisions"
            )
        digest = hashlib.sha256()
        digest.update(SELECTION_SEED.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_digest.encode("ascii"))
        digest.update(struct.pack("<Q", source_index))
        digest.update(token_slice)
        digest.update(mask)
        records.append(
            TrajectoryRecord(
                source_index=source_index,
                token_start=start,
                token_end=end,
                decision_count=decisions,
                postflop_decision_count=postflop,
                stable_key=digest.hexdigest(),
            )
        )
    return records, token_bytes, mask_bytes, meta


def select_source_indexes(
    records: Sequence[TrajectoryRecord],
    target_postflop_share: Decimal | None,
) -> tuple[set[int], dict[str, Any]]:
    """Select one nested cohort, minimizing absolute decision-share error."""

    postflop_records = [record for record in records if record.has_postflop_decision]
    preflop_only = sorted(
        (record for record in records if not record.has_postflop_decision),
        key=lambda record: record.stable_key,
    )
    postflop_decisions = sum(
        record.postflop_decision_count for record in postflop_records
    )
    base_decisions = sum(record.decision_count for record in postflop_records)
    if not postflop_records or postflop_decisions <= 0:
        raise ValueError("source training data has no postflop-actor trajectories")

    added_count = 0
    added_decisions = 0
    if target_postflop_share is not None:
        if not Decimal(0) < target_postflop_share < Decimal(1):
            raise ValueError("target_postflop_share must be between zero and one")
        best = (
            abs(Decimal(postflop_decisions) / Decimal(base_decisions) - target_postflop_share),
            0,
            0,
        )
        running_decisions = 0
        for count, record in enumerate(preflop_only, start=1):
            running_decisions += record.decision_count
            error = abs(
                Decimal(postflop_decisions)
                / Decimal(base_decisions + running_decisions)
                - target_postflop_share
            )
            candidate = (error, count, running_decisions)
            if candidate < best:
                best = candidate
        _, added_count, added_decisions = best

    selected = {
        record.source_index
        for record in (*postflop_records, *preflop_only[:added_count])
    }
    selected_records = [record for record in records if record.source_index in selected]
    decisions = sum(record.decision_count for record in selected_records)
    achieved = Decimal(postflop_decisions) / Decimal(decisions)
    return selected, {
        "trajectories": len(selected_records),
        "decisions": decisions,
        "postflop_decisions": postflop_decisions,
        "postflop_share": str(achieved),
        "postflop_actor_trajectories": len(postflop_records),
        "added_preflop_only_trajectories": added_count,
        "added_preflop_only_decisions": added_decisions,
    }


def _write_selected_training(
    output_dir: Path,
    records: Sequence[TrajectoryRecord],
    selected: set[int],
    token_bytes: bytes,
    mask_bytes: bytes,
) -> tuple[int, int]:
    token_count = 0
    trajectory_count = 0
    with (
        (output_dir / "train.bin").open("wb") as tokens_handle,
        (output_dir / "train_loss_mask.bin").open("wb") as mask_handle,
        (output_dir / "train.idx").open("wb") as index_handle,
        (output_dir / "train_source_indexes.bin").open("wb") as source_handle,
    ):
        for record in records:
            if record.source_index not in selected:
                continue
            index_handle.write(struct.pack("<Q", token_count))
            source_handle.write(struct.pack("<I", record.source_index))
            tokens_handle.write(
                token_bytes[record.token_start * 2 : record.token_end * 2]
            )
            mask_handle.write(mask_bytes[record.token_start : record.token_end])
            token_count += record.token_end - record.token_start
            trajectory_count += 1
        for handle in (tokens_handle, mask_handle, index_handle, source_handle):
            handle.flush()
            os.fsync(handle.fileno())
    return trajectory_count, token_count


def _copy_natural_validation(source_dir: Path, output_dir: Path) -> None:
    for name in ("val.bin", "val_loss_mask.bin", "val.idx"):
        shutil.copyfile(source_dir / name, output_dir / name)


def _source_index_digest(indexes: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for index in indexes:
        digest.update(struct.pack("<I", index))
    return digest.hexdigest()


def build_postflop_cohorts(
    source_dir: str | Path,
    output_root: str | Path,
    specs: Sequence[PostflopCohortSpec] = POSTFLOP_ENRICHMENT_SPECS,
) -> list[dict[str, Any]]:
    """Build the complete enrichment ladder without reading the held-out test."""

    source_dir = Path(source_dir)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    records, token_bytes, mask_bytes, source_meta = scan_training_trajectories(
        source_dir
    )
    source_fingerprint = dataset_fingerprint(source_dir, ("train", "val"))
    selections = {
        spec.name: select_source_indexes(records, spec.target_postflop_share)
        for spec in specs
    }

    ordered_by_target = sorted(
        (
            (spec.target_postflop_share, selections[spec.name][0])
            for spec in specs
            if spec.target_postflop_share is not None
        ),
        key=lambda item: item[0],
    )
    for (_, broader), (_, narrower) in zip(ordered_by_target, ordered_by_target[1:]):
        if not narrower.issubset(broader):
            raise AssertionError("enrichment selections are not nested")
    extreme = [
        selections[spec.name][0]
        for spec in specs
        if spec.target_postflop_share is None
    ]
    if len(extreme) > 1:
        raise ValueError("only one extreme postflop-actor cohort may be specified")
    if extreme and any(not extreme[0].issubset(selected) for _, selected in ordered_by_target):
        raise AssertionError("the extreme cohort is not nested inside every target cohort")

    reports: list[dict[str, Any]] = []
    for spec in specs:
        output_dir = output_root / spec.dataset_identity
        if output_dir.exists():
            raise FileExistsError(f"cohort output already exists: {output_dir}")
        selected, counts = selections[spec.name]
        with tempfile.TemporaryDirectory(
            prefix=f".{output_dir.name}.", dir=output_root
        ) as temporary_name:
            temporary = Path(temporary_name)
            trajectories, tokens = _write_selected_training(
                temporary, records, selected, token_bytes, mask_bytes
            )
            if trajectories != counts["trajectories"]:
                raise AssertionError("written trajectory count changed during cohort build")
            _copy_natural_validation(source_dir, temporary)
            meta = dict(source_meta)
            meta["dataset_identity"] = spec.dataset_identity
            meta["cohort"] = {
                "format_version": COHORT_FORMAT_VERSION,
                "kind": "postflop_decision_enrichment",
                "selection_seed": SELECTION_SEED,
                "target_postflop_share": (
                    None
                    if spec.target_postflop_share is None
                    else str(spec.target_postflop_share)
                ),
                "achieved_postflop_share": counts["postflop_share"],
                "validation_policy": "unchanged_natural_validation",
                "test_policy": "sealed_and_intentionally_absent",
            }
            with (temporary / "meta.pkl").open("wb") as handle:
                pickle.dump(meta, handle, protocol=pickle.HIGHEST_PROTOCOL)
                handle.flush()
                os.fsync(handle.fileno())

            selected_in_output_order = [
                record.source_index
                for record in records
                if record.source_index in selected
            ]
            manifest = {
                "format_version": COHORT_FORMAT_VERSION,
                "dataset_identity": spec.dataset_identity,
                "source_dir": source_dir.as_posix(),
                "source_training_validation_fingerprint": source_fingerprint,
                "selection_seed": SELECTION_SEED,
                "target_postflop_share": (
                    None
                    if spec.target_postflop_share is None
                    else str(spec.target_postflop_share)
                ),
                "counts": {**counts, "tokens": tokens},
                "selected_source_indexes_sha256": _source_index_digest(
                    selected_in_output_order
                ),
                "validation_files": {
                    name: {
                        "bytes": (temporary / name).stat().st_size,
                        "sha256": _sha256(temporary / name),
                    }
                    for name in ("val.bin", "val_loss_mask.bin", "val.idx")
                },
                "test_policy": "sealed_and_intentionally_absent",
            }
            _write_json(temporary / "cohort_manifest.json", manifest)
            _write_json(
                temporary / "stats.json",
                {
                    "dataset_identity": spec.dataset_identity,
                    "counts": counts,
                    "natural_validation_unchanged": True,
                },
            )
            validation = validate_postflop_cohort(source_dir, temporary)
            _write_json(temporary / "validation_report.json", validation)
            if not validation["valid"]:
                raise ValueError(
                    f"generated cohort {spec.name} failed validation: "
                    f"{validation['errors']}"
                )
            os.replace(temporary, output_dir)
        reports.append(
            {
                "name": spec.name,
                "output_dir": output_dir.as_posix(),
                **counts,
            }
        )
    return reports


def validate_postflop_cohort(
    source_dir: str | Path, cohort_dir: str | Path
) -> dict[str, Any]:
    """Prove source alignment, selection identity, and natural validation reuse."""

    source_dir = Path(source_dir)
    cohort_dir = Path(cohort_dir)
    errors: list[str] = []
    manifest = json.loads(
        (cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8")
    )
    records, source_tokens, source_masks, _ = scan_training_trajectories(source_dir)
    target_text = manifest.get("target_postflop_share")
    target = None if target_text is None else Decimal(target_text)
    expected, expected_counts = select_source_indexes(records, target)

    source_index_bytes = (cohort_dir / "train_source_indexes.bin").read_bytes()
    if len(source_index_bytes) % 4:
        errors.append("train_source_indexes.bin is not aligned to uint32 entries")
        source_indexes: tuple[int, ...] = ()
    else:
        source_indexes = tuple(
            value[0] for value in struct.iter_unpack("<I", source_index_bytes)
        )
    if set(source_indexes) != expected or len(source_indexes) != len(expected):
        errors.append("selected source indexes do not match the deterministic cohort")
    if _source_index_digest(source_indexes) != manifest.get(
        "selected_source_indexes_sha256"
    ):
        errors.append("selected source-index digest does not match the manifest")

    cohort_tokens = (cohort_dir / "train.bin").read_bytes()
    cohort_masks = (cohort_dir / "train_loss_mask.bin").read_bytes()
    if len(cohort_tokens) % 2 or len(cohort_masks) != len(cohort_tokens) // 2:
        errors.append("cohort training token and loss-mask files are misaligned")
        cohort_offsets: tuple[int, ...] = ()
    else:
        try:
            cohort_offsets = _read_offsets(
                cohort_dir / "train.idx", len(cohort_tokens) // 2
            )
        except ValueError as exc:
            errors.append(str(exc))
            cohort_offsets = ()
    if len(cohort_offsets) != len(source_indexes):
        errors.append("cohort index and source-index sidecar counts differ")
    else:
        cohort_ends = cohort_offsets[1:] + (len(cohort_tokens) // 2,)
        by_index = {record.source_index: record for record in records}
        for output_index, (source_index, start, end) in enumerate(
            zip(source_indexes, cohort_offsets, cohort_ends)
        ):
            record = by_index.get(source_index)
            if record is None:
                errors.append(f"output trajectory {output_index} has an invalid source index")
                break
            expected_tokens = source_tokens[
                record.token_start * 2 : record.token_end * 2
            ]
            expected_masks = source_masks[record.token_start : record.token_end]
            if (
                cohort_tokens[start * 2 : end * 2] != expected_tokens
                or cohort_masks[start:end] != expected_masks
            ):
                errors.append(
                    f"output trajectory {output_index} differs from source trajectory "
                    f"{source_index}"
                )
                break

    for name in ("val.bin", "val_loss_mask.bin", "val.idx"):
        source_path = source_dir / name
        cohort_path = cohort_dir / name
        if not cohort_path.is_file() or _sha256(cohort_path) != _sha256(source_path):
            errors.append(f"{name} is not byte-identical to natural validation")
    unexpected_test = [
        name
        for name in ("test.bin", "test_loss_mask.bin", "test.idx")
        if (cohort_dir / name).exists()
    ]
    if unexpected_test:
        errors.append(f"sealed test artifacts must be absent: {unexpected_test}")

    try:
        with (cohort_dir / "meta.pkl").open("rb") as handle:
            meta = pickle.load(handle)
        if meta.get("dataset_identity") != manifest.get("dataset_identity"):
            errors.append("meta.pkl and cohort manifest dataset identities differ")
    except (OSError, pickle.UnpicklingError) as exc:
        errors.append(f"cannot load cohort meta.pkl: {exc}")

    if manifest.get("counts") != {
        **expected_counts,
        "tokens": len(cohort_tokens) // 2,
    }:
        errors.append("manifest counts do not match the deterministic selection")
    return {
        "valid": not errors,
        "errors": errors,
        "dataset_identity": manifest.get("dataset_identity"),
        "counts": expected_counts,
        "natural_validation_unchanged": not any(
            error.endswith("is not byte-identical to natural validation")
            for error in errors
        ),
        "sealed_test_absent": not unexpected_test,
    }
