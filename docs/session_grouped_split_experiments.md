# Session-grouped split experiments

## Purpose

This protocol measures whether the selected PokerGPT training recipe is robust
to the particular validation sessions in the original v0.8.1 split. It does
not replace or revise the frozen held-out test report.

The experiment uses five-fold grouped validation over the 9,500 hands that were
originally assigned to train or validation. The original 500 test hands and
their four session groups remain assigned to `test` in every fold and are never
model-evaluated.

## Preregistered comparison

Every fold trains two models from scratch with seed 4099:

- `baseline`: the original `3e-4 / 3e-5` learning-rate schedule and dropout
  `0.1`;
- `selected`: the pragmatic `1e-4 / 1e-5` schedule and dropout `0`.

Both arms retain the 10.8M model, weight decay `0.1`, deterministic CUDA BF16,
complete-trajectory `64 x 2` batching, 8,000 optimizer steps, validation every
250 steps, and selection by minimum validation loss. Within a fold the arms
use identical train and validation trajectories.

The primary outcome is replay-aware validation postflop mapped-action
accuracy. Secondary outcomes are validation loss, overall mapped-action
accuracy, illegal-move rate, and conditional sizing-range error. Throughput and
elapsed time are excluded when another GPU workload overlaps a run.

## Allocation and artifact invariants

`build_split_experiments.py` assigns complete session groups with a deterministic
largest-session-first allocator. Stable SHA-256 values resolve ties. Across the
five folds:

- every one of the 88 exploratory session groups appears in validation exactly
  once;
- validation folds are pairwise disjoint;
- train, validation, and test session groups have zero overlap within every
  fold;
- validation contains 17-18 sessions and 1,891-1,912 hands per fold;
- the original test membership is locked before allocation.

All five prepared artifact sets pass the normal framing, alignment,
multi-target, token-range, context-length, and group-isolation validator.
`test.bin`, `test.idx`, and `test_loss_mask.bin` are byte-identical to the
original v0.8.1 artifacts in every fold.

## Reproduction

```powershell
python build_split_experiments.py data/selected_nt_6max_v0.8.1.jsonl `
  --output-dir data/split_experiments/session_cv_v1 `
  --folds 5 `
  --seed pokergpt-v081-session-cv-v1

foreach ($fold in 1..5) {
  python prepare_poker.py C:\path\to\poker-hand-histories.zip `
    --selection "data/split_experiments/session_cv_v1/fold-$fold/selection.jsonl" `
    --output-dir "data/split_experiments/session_cv_v1/fold-$fold/processed"
  python validate_artifacts.py `
    "data/split_experiments/session_cv_v1/fold-$fold/processed" `
    --selection "data/split_experiments/session_cv_v1/fold-$fold/selection.jsonl"
}

python build_split_training_configs.py `
  data/split_experiments/session_cv_v1/manifest.json `
  --output-dir configs/split_cv_v1 `
  --recipe baseline=configs/baseline_v0.8.1.json `
  --recipe selected=configs/pretrain_selected_v0.8.1_seed4099.json `
  --training-seed 4099 `
  --run-prefix splitcv-v1

python run_split_training_suite.py configs/split_cv_v1/manifest.json

python evaluate_split_training_suite.py configs/split_cv_v1/manifest.json `
  --archive C:\path\to\poker-hand-histories.zip
```

The suite runner skips completed 8,000-step runs, exactly resumes incomplete
atomic checkpoints, and permits at most two process-level retries for a
transient CUDA error. Any non-CUDA failure or exhausted retry stops the suite.
The evaluator accepts validation only in this workflow and writes the
consolidated report under `reports/session-cv-v1/`.

## Result

All ten runs completed their 8,000-step schedules. Across the five folds, the
original baseline recipe averaged 64.473% postflop mapped-action accuracy and
the selected recipe averaged 65.239%, a paired gain of 0.766 percentage
points. The selected recipe improved postflop accuracy in every fold, with
paired gains from 0.070 to 1.464 points.

Mean overall mapped-action accuracy improved from 78.213% to 81.014%, and mean
best validation loss fell from 0.656514 to 0.588013. Mean conditional
sizing-range error improved by 1.166 points. Mean illegal-move rate increased
from 0.089% to 0.116%; fold 4 contributed 48 selected-recipe illegal moves and
is retained as a stability warning.

The split study supports the direction and consistency of the selected recipe,
but its mean 0.766-point postflop gain is below the preregistered one-point
advancement threshold. Treat the postflop effect as robust but modest, while
the loss and overall-action improvements are strong. Throughput is excluded
because another GPU workload overlapped part of the suite. The held-out test
was not evaluated.
