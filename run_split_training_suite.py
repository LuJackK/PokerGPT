from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from poker_model.checkpoint import load_checkpoint


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _checkpoint_step(path: Path) -> int | None:
    if not path.is_file():
        return None
    return int(load_checkpoint(path, map_location="cpu")["optimizer_step"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or exactly resume every preregistered split-CV training run."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--max-cuda-retries", type=int, default=2)
    args = parser.parse_args()
    if args.max_cuda_retries < 0:
        parser.error("--max-cuda-retries must be nonnegative")

    repo_root = Path(__file__).resolve().parent
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    status_path = args.manifest.parent / "suite_status.json"
    status: dict[str, Any] = {
        "format_version": 1,
        "protocol": manifest["protocol"],
        "started_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "runs": [],
    }
    log_dir = repo_root / "runs" / "_launch_logs" / "split_cv_v1"
    log_dir.mkdir(parents=True, exist_ok=True)

    for planned in manifest["runs"]:
        run_id = str(planned["run_id"])
        config_path = Path(planned["config"])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        max_steps = int(config["training"]["max_steps"])
        run_dir = repo_root / str(config["runs_dir"]) / run_id
        latest = run_dir / "latest.pt"
        record: dict[str, Any] = {
            "run_id": run_id,
            "fold": int(planned["fold"]),
            "recipe": str(planned["recipe"]),
            "max_steps": max_steps,
            "attempts": [],
        }
        status["runs"].append(record)
        current_step = _checkpoint_step(latest)
        if current_step is not None and current_step >= max_steps:
            record.update(
                {
                    "status": "complete",
                    "completed_step": current_step,
                    "note": "already complete before suite launch",
                }
            )
            status["updated_utc"] = _utc_now()
            _write_status(status_path, status)
            print(f"SKIP {run_id}: complete at step {current_step}", flush=True)
            continue

        for attempt_number in range(1, args.max_cuda_retries + 2):
            current_step = _checkpoint_step(latest)
            command = [sys.executable, str(repo_root / "train_poker.py"), str(config_path)]
            mode = "fresh"
            if current_step is not None:
                command.extend(["--resume", str(latest)])
                mode = "resume"
            stdout_path = log_dir / f"{run_id}.attempt{attempt_number}.stdout.log"
            stderr_path = log_dir / f"{run_id}.attempt{attempt_number}.stderr.log"
            attempt = {
                "attempt": attempt_number,
                "mode": mode,
                "starting_step": current_step or 0,
                "started_utc": _utc_now(),
                "stdout": stdout_path.resolve().as_posix(),
                "stderr": stderr_path.resolve().as_posix(),
            }
            record["attempts"].append(attempt)
            record["status"] = "running"
            status["updated_utc"] = _utc_now()
            _write_status(status_path, status)
            print(
                f"START {run_id}: {mode} from step {current_step or 0}",
                flush=True,
            )
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
                "w", encoding="utf-8"
            ) as stderr:
                result = subprocess.run(
                    command,
                    cwd=repo_root,
                    stdout=stdout,
                    stderr=stderr,
                    check=False,
                )
            attempt["finished_utc"] = _utc_now()
            attempt["return_code"] = result.returncode
            completed_step = _checkpoint_step(latest)
            attempt["completed_step"] = completed_step
            if result.returncode == 0 and completed_step == max_steps:
                record.update(
                    {
                        "status": "complete",
                        "completed_step": completed_step,
                        "completed_utc": _utc_now(),
                    }
                )
                print(f"DONE {run_id}: step {completed_step}", flush=True)
                break
            error_text = stderr_path.read_text(encoding="utf-8", errors="replace")
            cuda_transient = (
                "CUDA error" in error_text or "illegal memory access" in error_text
            )
            attempt["cuda_transient"] = cuda_transient
            if not cuda_transient or attempt_number > args.max_cuda_retries:
                record.update(
                    {
                        "status": "failed",
                        "completed_step": completed_step,
                        "failure": (
                            "non-CUDA training failure"
                            if not cuda_transient
                            else "CUDA retry limit exhausted"
                        ),
                    }
                )
                status["updated_utc"] = _utc_now()
                _write_status(status_path, status)
                raise SystemExit(
                    f"training suite stopped at {run_id}; see {stderr_path}"
                )
            print(
                f"RETRY {run_id}: transient CUDA failure after step {completed_step}",
                flush=True,
            )
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    status["status"] = "complete"
    status["completed_utc"] = _utc_now()
    status["updated_utc"] = _utc_now()
    _write_status(status_path, status)
    print("SUITE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
