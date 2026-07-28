from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from . import (
    ARTIFACT_FORMAT,
    PLURIBUS_HERO_DATASET_IDENTITY,
    PLURIBUS_HERO_PROVENANCE,
    PREPARED_OUTPUT_NAMES,
    __version__,
)
from .io_utils import read_jsonl
from .phh import Decision, build_hero_trajectories, iter_archive_hand_decisions
from .tokenizer import (
    CONTEXT_ONLY_RANGE_TOKENS,
    DECISION_TOKENS,
    POSITION_TOKENS,
    RANGE_TOKENS,
    SIZING_OUTPUT_TOKENS,
    EncodedTrajectory,
    PokerTokenizer,
    default_range_representatives,
)


@dataclass(frozen=True)
class PrepareOptions:
    block_size: int = 320
    max_member_bytes: int = 64 * 1024 * 1024
    max_members: int | None = None
    audit_samples: int = 20
    hero_player_name: str | None = None
    dataset_identity: str | None = None


class SplitWriter:
    def __init__(self, output_dir: Path, split: str) -> None:
        self.split = split
        self.paths = {
            "tokens": output_dir / f"{split}.bin",
            "mask": output_dir / f"{split}_loss_mask.bin",
            "index": output_dir / f"{split}.idx",
        }
        self.temporary = {
            key: path.with_suffix(path.suffix + ".tmp") for key, path in self.paths.items()
        }
        self.handles = {key: path.open("wb") for key, path in self.temporary.items()}
        self.token_count = 0
        self.trajectory_count = 0

    def write(self, encoded: EncodedTrajectory) -> None:
        self.handles["index"].write(struct.pack("<Q", self.token_count))
        self.handles["tokens"].write(struct.pack(f"<{len(encoded.ids)}H", *encoded.ids))
        self.handles["mask"].write(bytes(encoded.loss_mask))
        self.token_count += len(encoded.ids)
        self.trajectory_count += 1

    def close(self, commit: bool = True) -> None:
        for handle in self.handles.values():
            if handle.closed:
                continue
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        if commit:
            for key, target in self.paths.items():
                self.temporary[key].replace(target)
        else:
            for path in self.temporary.values():
                path.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _median_decimal(values: list[Decimal]) -> Decimal:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def prepare_dataset(
    zip_path: Path,
    selection_path: Path,
    output_dir: Path,
    options: PrepareOptions = PrepareOptions(),
) -> dict[str, Any]:
    zip_path = Path(zip_path)
    selection_path = Path(selection_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = list(read_jsonl(selection_path))
    if options.max_members is not None:
        selection = selection[: options.max_members]
    if not selection:
        raise ValueError("Selection is empty")
    hero_player_name = options.hero_player_name
    if hero_player_name is not None and not hero_player_name:
        raise ValueError("hero_player_name must be nonempty when provided")
    dataset_identity = options.dataset_identity or (
        PLURIBUS_HERO_DATASET_IDENTITY
        if hero_player_name == "Pluribus"
        else ARTIFACT_FORMAT
    )
    invalid_contract_rows = [
        row
        for row in selection
        if row.get("source_folder") != "pluribus"
        or tuple(row.get("selected_player_counts", ())) != (6,)
    ]
    if invalid_contract_rows:
        member = invalid_contract_rows[0].get("member", "<unknown>")
        raise ValueError(
            "The fixed training schema accepts only selected Pluribus six-max rows; "
            f"first mismatch: {member}"
        )
    tokenizer = PokerTokenizer()
    writers = {
        split: SplitWriter(output_dir, split) for split in ("train", "val", "test")
    }
    counts: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    context_token_counts: Counter[str] = Counter()
    supervised_token_counts: Counter[str] = Counter()
    sequence_lengths: list[int] = []
    decisions_per_trajectory: list[int] = []
    errors: list[dict[str, str]] = []
    audit: list[dict[str, Any]] = []
    training_range_ratios: dict[str, list[Decimal]] = {
        token: [] for token in SIZING_OUTPUT_TOKENS
    }
    provenance_path = output_dir / PLURIBUS_HERO_PROVENANCE
    provenance_temporary = provenance_path.with_suffix(provenance_path.suffix + ".tmp")
    provenance_handle = (
        provenance_temporary.open("w", encoding="utf-8", newline="\n")
        if hero_player_name is not None
        else None
    )
    committed = False
    try:
        for selected, decisions, error in iter_archive_hand_decisions(
            zip_path, selection, options.max_member_bytes
        ):
            if error:
                errors.append({"member": selected["member"], "error": error})
                counts["parse_errors"] += 1
                continue
            assert decisions is not None and decisions
            counts["hands_processed"] += 1
            allowed_counts = selected.get("selected_player_counts")
            if allowed_counts and decisions[0].player_count not in allowed_counts:
                counts["player_count_skipped"] += 1
                continue
            split = selected.get("split")
            if split not in writers:
                errors.append({"member": selected["member"], "error": f"invalid_split:{split}"})
                counts["invalid_split"] += 1
                continue
            if hero_player_name is None:
                trajectories = build_hero_trajectories(decisions)
            else:
                player_names = decisions[0].player_names
                matching_seats = [
                    seat
                    for seat, player_name in enumerate(player_names)
                    if player_name == hero_player_name
                ]
                if len(matching_seats) != 1:
                    raise ValueError(
                        f"Expected exactly one player named {hero_player_name!r} in "
                        f"{selected['member']}:{decisions[0].hand_key}; found "
                        f"{len(matching_seats)}"
                    )
                trajectories = build_hero_trajectories(
                    decisions, heroes={matching_seats[0]}
                )
                if not trajectories:
                    counts[f"split:{split}:hero_no_decision_hands"] += 1
            counts[f"split:{split}:hands"] += 1
            if hero_player_name is None:
                acting_players = len({decision.actor for decision in decisions})
                counts["unknown_hero_trajectories_skipped"] += (
                    acting_players - len(trajectories)
                )
            for trajectory in trajectories:
                if hero_player_name is not None and trajectory.hero_name != hero_player_name:
                    raise ValueError(
                        f"Selected trajectory hero is {trajectory.hero_name!r}, expected "
                        f"{hero_player_name!r}: {trajectory.member}:{trajectory.hand_key}"
                    )
                encoded = tokenizer.encode_trajectory(trajectory)
                if len(encoded.ids) > options.block_size:
                    raise ValueError(
                        f"Complete trajectory is {len(encoded.ids)} tokens, exceeding "
                        f"block_size={options.block_size}: {trajectory.member}:"
                        f"{trajectory.hand_key}:p{trajectory.hero + 1}. Increase block size; "
                        "history truncation is disabled."
                    )
                writers[split].write(encoded)
                token_counts.update(encoded.tokens)
                context_token_counts.update(
                    token
                    for token, supervised in zip(encoded.tokens, encoded.loss_mask)
                    if not supervised
                )
                supervised_token_counts.update(
                    token
                    for token, supervised in zip(encoded.tokens, encoded.loss_mask)
                    if supervised
                )
                sequence_lengths.append(len(encoded.ids))
                decisions_per_trajectory.append(trajectory.decision_count)
                counts[f"split:{split}:trajectories"] += 1
                counts[f"split:{split}:tokens"] += len(encoded.ids)
                counts[f"source:{selected.get('source_folder', 'unknown')}:trajectories"] += 1
                decision_actor_names: list[str] = []
                postflop_decisions = 0
                for item in trajectory.items:
                    if not isinstance(item, Decision):
                        continue
                    actor_name = (
                        item.player_names[item.actor]
                        if len(item.player_names) == item.player_count
                        else ""
                    )
                    decision_actor_names.append(actor_name)
                    if item.street != "PREFLOP":
                        postflop_decisions += 1
                    counts[f"action:{item.target_action}"] += 1
                    decision_token = tokenizer.hero_decision_token(item)
                    counts[f"decision_token:{decision_token}"] += 1
                    if split == "train" and decision_token in training_range_ratios:
                        training_range_ratios[decision_token].append(
                            item.target_amount_pot
                        )
                    counts[f"street:{item.street}"] += 1
                    counts["supervised_decisions"] += 1
                    counts[f"split:{split}:supervised_decisions"] += 1
                    if item.street != "PREFLOP":
                        counts["postflop_supervised_decisions"] += 1
                        counts[
                            f"split:{split}:postflop_supervised_decisions"
                        ] += 1
                if provenance_handle is not None:
                    provenance_handle.write(
                        json.dumps(
                            {
                                "split": split,
                                "trajectory_index": writers[split].trajectory_count - 1,
                                "member": trajectory.member,
                                "hand_key": trajectory.hand_key,
                                "split_group": selected.get(
                                    "split_group", selected["member"]
                                ),
                                "hero_source_seat": trajectory.hero + 1,
                                "hero_player_name": trajectory.hero_name,
                                "decision_count": trajectory.decision_count,
                                "postflop_decision_count": postflop_decisions,
                                "supervised_actor_names": decision_actor_names,
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                if len(audit) < options.audit_samples:
                    audit.append(
                        {
                            "member": selected["member"],
                            "hand_key": trajectory.hand_key,
                            "hero_source_seat": trajectory.hero + 1,
                            "hero_player_name": trajectory.hero_name,
                            "split": split,
                            "decision_count": trajectory.decision_count,
                            "tokens": encoded.tokens,
                            "loss_positions": [
                                index for index, bit in enumerate(encoded.loss_mask) if bit
                            ],
                        }
                    )
        for writer in writers.values():
            writer.close(commit=True)
        if provenance_handle is not None:
            provenance_handle.flush()
            os.fsync(provenance_handle.fileno())
            provenance_handle.close()
            provenance_temporary.replace(provenance_path)
        committed = True
    finally:
        if not committed:
            for writer in writers.values():
                writer.close(commit=False)
            if provenance_handle is not None and not provenance_handle.closed:
                provenance_handle.close()
            provenance_temporary.unlink(missing_ok=True)

    (output_dir / "parse_errors.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in errors), encoding="utf-8"
    )
    (output_dir / "audit_samples.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in audit), encoding="utf-8"
    )
    fallback_representatives = default_range_representatives()
    sizing_output_tokens = (
        tuple(
            token
            for token in SIZING_OUTPUT_TOKENS
            if training_range_ratios[token]
        )
        if hero_player_name is not None
        else SIZING_OUTPUT_TOKENS
    )
    decision_tokens = (
        ("ACTION_FOLD", "ACTION_PASSIVE", *sizing_output_tokens, "ACTION_ALL_IN")
        if hero_player_name is not None
        else DECISION_TOKENS
    )
    context_only_range_tokens = (
        tuple(token for token in RANGE_TOKENS if token not in sizing_output_tokens)
        if hero_player_name is not None
        else CONTEXT_ONLY_RANGE_TOKENS
    )
    range_representatives: dict[str, str] = {}
    range_representative_sources: dict[str, str] = {}
    for token in sizing_output_tokens:
        observed = training_range_ratios[token]
        if observed:
            representative = _median_decimal(observed)
            source = (
                "named_hero_training_target_median"
                if hero_player_name is not None
                else "training_split_median"
            )
        else:
            representative = fallback_representatives[token]
            source = "deterministic_in_bucket_fallback"
        range_representatives[token] = str(representative)
        range_representative_sources[token] = source

    meta = {
        "version": __version__,
        "format": ARTIFACT_FORMAT,
        "dataset_identity": dataset_identity,
        "perspective_mode": (
            "named_hero_only" if hero_player_name is not None else "all_known_actors"
        ),
        "hero_player_name": hero_player_name,
        "provenance_file": (
            PLURIBUS_HERO_PROVENANCE if hero_player_name is not None else None
        ),
        "vocab_size": len(tokenizer.itos),
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos,
        "token_dtype": "uint16_le",
        "loss_mask_dtype": "uint8",
        "index_dtype": "uint64_le_token_offset",
        "block_size": options.block_size,
        "pad_token_id": tokenizer.stoi["<PAD>"],
        "decision_tokens": list(decision_tokens),
        "decision_token_ids": [tokenizer.stoi[token] for token in decision_tokens],
        "range_tokens": list(RANGE_TOKENS),
        "sizing_output_tokens": list(sizing_output_tokens),
        "context_only_range_tokens": list(context_only_range_tokens),
        "position_tokens": list(POSITION_TOKENS),
        "range_representative_ratio": range_representatives,
        "range_representative_source": range_representative_sources,
        "normalization": {
            "chip_arithmetic": "decimal_exact",
            "unit": "big_blind",
            "chip_denominations": "arbitrary; all amounts normalized by the big blind",
            "amount_features": [
                "incremental_chips_over_big_blind",
                "incremental_chips_over_pot_before_action",
            ],
            "amount_buckets": "shared non-overlapping RANGE_* tokens",
            "state_features": ["remaining_stack_over_pot_before_decision"],
        },
        "privacy": (
            f"one complete trajectory for named hero {hero_player_name}; "
            "opponent private cards omitted"
            if hero_player_name is not None
            else "one complete trajectory per hero; opponent private cards omitted"
        ),
        "legality": "not encoded or stored; replay validates source actions only",
        "game_contract": {
            "variant": "NT",
            "players": 6,
            "starting_depth_bb": "100",
            "antes": False,
            "straddles": False,
            "blinds_bb": ["0.5", "1"],
        },
        "perspective": (
            "hero is PLAYER_1; other seats numbered clockwise; one hero-position "
            "token anchors all seats"
        ),
        "events": "public actions and board reveals are chronological; blind posts are implicit in position",
        "observations": (
            "hero cards, nonempty complete current board, public pot, call amount, "
            "status, and per-player stack-to-pot state precede each hero decision"
        ),
        "loss": "exactly one compressed decision-token target per hero decision",
        "sizing_outputs": (
            "only corpus-observed non-all-in sizing ranges are decodable; deeper "
            "range tokens remain context-only"
        ),
        "batching": "sample complete indexed trajectories; never random-crop across boundaries",
    }
    with (output_dir / "meta.pkl").open("wb") as handle:
        pickle.dump(meta, handle)
    stats = {
        "selection_rows": len(selection),
        "dataset_identity": dataset_identity,
        "counts": dict(sorted(counts.items())),
        "trajectory_length": {
            "min": min(sequence_lengths, default=0),
            "median": _percentile(sequence_lengths, 0.5),
            "p95": _percentile(sequence_lengths, 0.95),
            "p99": _percentile(sequence_lengths, 0.99),
            "max": max(sequence_lengths, default=0),
            "mean": sum(sequence_lengths) / max(len(sequence_lengths), 1),
            "over_block_size": sum(length > options.block_size for length in sequence_lengths),
        },
        "decisions_per_trajectory": {
            "min": min(decisions_per_trajectory, default=0),
            "median": _percentile(decisions_per_trajectory, 0.5),
            "max": max(decisions_per_trajectory, default=0),
            "mean": sum(decisions_per_trajectory) / max(len(decisions_per_trajectory), 1),
        },
        "training_range_representative_samples": {
            token: len(values) for token, values in training_range_ratios.items()
        },
        "token_frequency": {
            token: {
                "total": token_counts[token],
                "context": context_token_counts[token],
                "supervised": supervised_token_counts[token],
            }
            for token in tokenizer.itos
        },
        "parse_error_count": len(errors),
        "writer_trajectories": {
            split: writer.trajectory_count for split, writer in writers.items()
        },
        "writer_tokens": {split: writer.token_count for split, writer in writers.items()},
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "pipeline_version": __version__,
        "archive": str(zip_path.resolve()),
        "archive_bytes": zip_path.stat().st_size,
        "selection": str(selection_path.resolve()),
        "selection_sha256": _sha256(selection_path),
        "options": asdict(options),
        "outputs": {
            name: {
                "bytes": (output_dir / name).stat().st_size,
                "sha256": _sha256(output_dir / name),
            }
            for name in (
                PREPARED_OUTPUT_NAMES
                + (
                    (PLURIBUS_HERO_PROVENANCE,)
                    if hero_player_name is not None
                    else ()
                )
            )
        },
    }
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return stats
