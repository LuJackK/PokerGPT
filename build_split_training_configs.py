from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


LABEL = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _recipe(value: str) -> tuple[str, Path]:
    label, separator, raw_path = value.partition("=")
    if not separator or not LABEL.fullmatch(label) or not raw_path:
        raise argparse.ArgumentTypeError(
            "--recipe must be LABEL=PATH with a lowercase alphanumeric/hyphen label"
        )
    return label, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build paired training configs for every grouped split fold."
    )
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe", action="append", type=_recipe, required=True)
    parser.add_argument("--training-seed", type=int, default=4099)
    parser.add_argument("--run-prefix", default="splitcv-v1")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"--output-dir is not empty: {args.output_dir}")
    if not LABEL.fullmatch(args.run_prefix):
        parser.error("--run-prefix must contain lowercase letters, digits, and hyphens")
    recipes = dict(args.recipe)
    if len(recipes) != len(args.recipe):
        parser.error("recipe labels must be unique")

    split_manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    generated: list[dict[str, Any]] = []
    repo_root = Path(__file__).resolve().parent
    for fold in split_manifest["folds"]:
        fold_index = int(fold["fold"])
        selection = Path(fold["selection"])
        data_dir = selection.parent / "processed"
        if not data_dir.is_dir():
            parser.error(f"processed fold data is missing: {data_dir}")
        try:
            configured_data_dir = data_dir.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            configured_data_dir = data_dir.resolve().as_posix()
        for label, template_path in recipes.items():
            config = json.loads(template_path.read_text(encoding="utf-8"))
            run_id = (
                f"{args.run_prefix}-fold{fold_index}-{label}-seed{args.training_seed}"
            )
            config["run_id"] = run_id
            config["data_dir"] = configured_data_dir
            config["training"]["seed"] = args.training_seed
            output = args.output_dir / f"{run_id}.json"
            _write_json_atomic(output, config)
            generated.append(
                {
                    "fold": fold_index,
                    "recipe": label,
                    "template": template_path.resolve().as_posix(),
                    "template_sha256": _sha256(template_path),
                    "config": output.resolve().as_posix(),
                    "config_sha256": _sha256(output),
                    "run_id": run_id,
                    "training_seed": args.training_seed,
                    "data_dir": configured_data_dir,
                }
            )
    manifest = {
        "format_version": 1,
        "protocol": "paired_recipes_across_session_grouped_folds",
        "split_manifest": args.split_manifest.resolve().as_posix(),
        "split_manifest_sha256": _sha256(args.split_manifest),
        "training_seed": args.training_seed,
        "recipes": sorted(recipes),
        "runs": generated,
    }
    _write_json_atomic(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
