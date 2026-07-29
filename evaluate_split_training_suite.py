from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Mapping

from poker_model.checkpoint import load_checkpoint
from poker_model.evaluator import (
    evaluate_split,
    load_evaluator_config,
    report_markdown,
    write_json,
    write_markdown,
)
from poker_model.run_tracking import canonical_json_sha256, file_identity


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _postflop_accuracy(report: Mapping[str, Any]) -> tuple[int, float]:
    street_metrics = report["metrics"]["per_street"]
    decisions = 0
    correct = 0.0
    for street in ("FLOP", "TURN", "RIVER"):
        item = street_metrics[street]
        count = int(item["decisions"])
        decisions += count
        correct += count * float(item["mapped_action_accuracy"])
    return decisions, correct / decisions


def _mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "sample_standard_deviation": statistics.stdev(values),
    }


def _summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Session-grouped split robustness",
        "",
        (
            "Five-fold validation over the 9,500 non-test hands. The original four "
            "test session groups were locked and were not evaluated."
        ),
        "",
        "## Per-fold results",
        "",
        "| Fold | Recipe | Best step | Validation loss | Overall action | Postflop action | Illegal moves | Conditional sizing error |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["runs"]:
        lines.append(
            "| {fold} | {recipe} | {best_step:,} | {validation_loss:.6f} | "
            "{overall:.3%} | {postflop:.3%} | {illegal_moves:,} | {sizing:.3%} |".format(
                fold=row["fold"],
                recipe=row["recipe"],
                best_step=row["best_step"],
                validation_loss=row["validation_loss"],
                overall=row["mapped_action_accuracy"],
                postflop=row["postflop_mapped_action_accuracy"],
                illegal_moves=row["illegal_moves"],
                sizing=row[
                    "conditional_sizing_range_error_on_aggressive_action_correct"
                ],
            )
        )
    lines.extend(
        [
            "",
            "## Across-fold comparison",
            "",
            "| Metric | Baseline mean (SD) | Selected mean (SD) | Selected - baseline |",
            "|---|---:|---:|---:|",
        ]
    )
    labels = {
        "validation_loss": "Validation loss",
        "mapped_action_accuracy": "Overall mapped-action accuracy",
        "postflop_mapped_action_accuracy": "Postflop mapped-action accuracy",
        "illegal_move_rate": "Illegal-move rate",
        "conditional_sizing_range_error_on_aggressive_action_correct": (
            "Conditional sizing-range error"
        ),
    }
    for key, label in labels.items():
        item = summary["aggregate"][key]
        percent = key != "validation_loss"
        if percent:
            baseline = (
                f"{item['baseline']['mean']:.3%} "
                f"({item['baseline']['sample_standard_deviation']:.3%})"
            )
            selected = (
                f"{item['selected']['mean']:.3%} "
                f"({item['selected']['sample_standard_deviation']:.3%})"
            )
            difference = f"{item['paired_difference']['mean']:+.3%}"
        else:
            baseline = (
                f"{item['baseline']['mean']:.6f} "
                f"({item['baseline']['sample_standard_deviation']:.6f})"
            )
            selected = (
                f"{item['selected']['mean']:.6f} "
                f"({item['selected']['sample_standard_deviation']:.6f})"
            )
            difference = f"{item['paired_difference']['mean']:+.6f}"
        lines.append(f"| {label} | {baseline} | {selected} | {difference} |")
    lines.extend(
        [
            "",
            "Training throughput and elapsed time are intentionally omitted because "
            "other GPU workloads overlapped part of this suite.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay-evaluate and summarize completed split-CV runs on validation only."
    )
    parser.add_argument("training_manifest", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--evaluator-template", type=Path, default=Path("configs/evaluator_v1.json")
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("reports/session-cv-v1")
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    training_manifest = json.loads(
        args.training_manifest.read_text(encoding="utf-8")
    )
    evaluator_template = json.loads(
        args.evaluator_template.read_text(encoding="utf-8")
    )
    result_rows: list[dict[str, Any]] = []

    for planned in training_manifest["runs"]:
        fold = int(planned["fold"])
        recipe = str(planned["recipe"])
        run_id = str(planned["run_id"])
        run_dir = repo_root / "runs" / run_id
        config_path = run_dir / "config.json"
        checkpoint_path = run_dir / "best.pt"
        fingerprint_path = run_dir / "dataset_fingerprint.json"
        if not all(
            path.is_file()
            for path in (config_path, checkpoint_path, fingerprint_path)
        ):
            raise FileNotFoundError(f"run is incomplete: {run_id}")
        run_config = json.loads(config_path.read_text(encoding="utf-8"))
        latest = load_checkpoint(run_dir / "latest.pt", map_location="cpu")
        max_steps = int(run_config["training"]["max_steps"])
        if int(latest["optimizer_step"]) != max_steps:
            raise ValueError(f"run did not reach max_steps: {run_id}")
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        dataset_fingerprint = json.loads(
            fingerprint_path.read_text(encoding="utf-8")
        )
        data_dir = repo_root / str(run_config["data_dir"])
        selection_path = (
            repo_root
            / "data"
            / "split_experiments"
            / "session_cv_v1"
            / f"fold-{fold}"
            / "selection.jsonl"
        )
        preprocessing_identity = file_identity(
            data_dir / "preprocessing_manifest.json"
        )
        evaluator_config = dict(evaluator_template)
        evaluator_config["evaluator_id"] = (
            "pokergpt-replay-evaluator-v1-session-cv-validation"
        )
        evaluator_config["candidate"] = {
            "run_id": run_id,
            "seed": int(run_config["training"]["seed"]),
            "optimizer_step": int(checkpoint["optimizer_step"]),
            "checkpoint_sha256": file_identity(checkpoint_path)["sha256"],
            "configuration_sha256": canonical_json_sha256(run_config),
            "dataset_fingerprint": dataset_fingerprint["digest"],
            "artifact_bundle_sha256": preprocessing_identity["sha256"],
            "artifact_bundle_note": (
                "Validation-only split experiment; identity is the fold preprocessing "
                "manifest rather than a release bundle."
            ),
        }
        config_output = (
            args.report_dir / "evaluator_configs" / f"{run_id}.json"
        )
        _write_json(config_output, evaluator_config)
        checked_config = load_evaluator_config(config_output)
        report = evaluate_split(
            checked_config,
            split="val",
            zip_path=args.archive,
            selection_path=selection_path,
            data_dir=data_dir,
            checkpoint_path=checkpoint_path,
        )
        run_report_dir = args.report_dir / run_id
        write_json(run_report_dir / "validation_report.json", report, exclusive=False)
        write_markdown(
            run_report_dir / "validation_report.md",
            report_markdown(report),
            exclusive=False,
        )
        postflop_decisions, postflop_accuracy = _postflop_accuracy(report)
        result_rows.append(
            {
                "fold": fold,
                "recipe": recipe,
                "run_id": run_id,
                "best_step": int(checkpoint["optimizer_step"]),
                "validation_loss": float(checkpoint["best_validation_loss"]),
                "decisions": int(report["metrics"]["decisions"]),
                "postflop_decisions": postflop_decisions,
                "mapped_action_accuracy": float(
                    report["metrics"]["mapped_action_accuracy"]
                ),
                "postflop_mapped_action_accuracy": postflop_accuracy,
                "illegal_moves": int(report["metrics"]["illegal_moves"]),
                "illegal_move_rate": float(
                    report["metrics"]["illegal_move_rate"]
                ),
                "conditional_sizing_range_error_on_aggressive_action_correct": float(
                    report["metrics"]["sizing"][
                        "range_error_rate_conditional_on_aggressive_action_correct"
                    ]
                ),
            }
        )

    by_fold_recipe = {
        (row["fold"], row["recipe"]): row for row in result_rows
    }
    folds = sorted({row["fold"] for row in result_rows})
    if any(
        (fold, recipe) not in by_fold_recipe
        for fold in folds
        for recipe in ("baseline", "selected")
    ):
        raise ValueError("every fold must contain baseline and selected reports")
    metric_keys = (
        "validation_loss",
        "mapped_action_accuracy",
        "postflop_mapped_action_accuracy",
        "illegal_move_rate",
        "conditional_sizing_range_error_on_aggressive_action_correct",
    )
    aggregate: dict[str, Any] = {}
    for key in metric_keys:
        baseline = [
            float(by_fold_recipe[(fold, "baseline")][key]) for fold in folds
        ]
        selected = [
            float(by_fold_recipe[(fold, "selected")][key]) for fold in folds
        ]
        differences = [
            selected_value - baseline_value
            for baseline_value, selected_value in zip(baseline, selected)
        ]
        aggregate[key] = {
            "baseline": _mean_sd(baseline),
            "selected": _mean_sd(selected),
            "paired_difference": _mean_sd(differences),
        }
    summary = {
        "format_version": 1,
        "protocol": "five_fold_session_grouped_validation_with_locked_test",
        "test_evaluated": False,
        "folds": folds,
        "training_seed": int(training_manifest["training_seed"]),
        "runs": sorted(result_rows, key=lambda row: (row["fold"], row["recipe"])),
        "aggregate": aggregate,
        "throughput_excluded": (
            "Other GPU workloads overlapped part of the suite."
        ),
    }
    _write_json(args.report_dir / "summary.json", summary)
    (args.report_dir / "summary.md").write_text(
        _summary_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
