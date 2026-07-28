# PokerGPT v0.8.1 selected pretraining recipe

Date: 2026-07-28

This record combines the completed validation-only learning-rate, dropout,
weight-decay, capacity, and baseline-seed studies and the resulting pragmatic
seed-4099 pretraining candidate. It does not use or revise the frozen
held-out-test report.

## Selected recipe

| Component | Selection |
|---|---|
| Data | v0.8.1 Pluribus six-max complete trajectories |
| Context | 320 tokens; reject rather than truncate longer trajectories |
| Model | 6 layers, 6 heads, 384 embedding width, 10,785,024 parameters |
| Dropout / bias | `0.0` / `false` |
| Optimizer | AdamW, betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay `0.1` |
| Learning-rate schedule | cosine, `1e-4` peak, `1e-5` minimum, 400 warmup steps |
| Training budget | 8,000 optimizer steps |
| Batch | 64 trajectories x 2 accumulation = 128 effective trajectories |
| Precision | CUDA BF16 on the RTX A4000 |
| Selection | minimum full-validation decision-token cross-entropy every 250 steps |

The completed one-run candidate uses
`configs/pretrain_selected_v0.8.1_seed4099.json` and is stored under
`runs/pretrain-selected-v081-seed4099/`.

## Evidence

- The `1e-4 / 1e-5` schedule beat the original `3e-4 / 3e-5` schedule by
  1.690 percentage points of replay-aware validation postflop mapped-action
  accuracy and reduced validation loss by 9.17%.
- Dropout `0` beat dropout `0.1` by 0.762 postflop points and reduced
  validation loss by 9.59%.
- Weight decay `0.1` retained a 0.066-point postflop advantage and a 0.92%
  validation-loss advantage over weight decay `0.01`. The lower-decay arm
  slightly improved overall accuracy and conditional sizing error, but it did
  not improve the primary metric or loss and therefore did not advance.
- The 10.8M model beat the 3.3M, 25.4M, and 85.3M candidates on the primary
  metric and remained the best validation-performance/memory tradeoff.

## Completed seed-4099 candidate

The run completed all 8,000 optimizer steps in 361.28 seconds. Minimum
full-validation decision-token cross-entropy selected step 7,500 at 0.570469;
the final step-8,000 validation loss was 0.576251. Peak PyTorch CUDA allocation
was 1.58 GiB.

The frozen replay evaluator then covered all 9,180 validation decisions:

| Metric | Result |
|---|---:|
| Joint decision-token accuracy | 78.987% |
| Mapped-action accuracy | 81.590% |
| Postflop mapped-action accuracy | 65.253% |
| Mapped-action top-2 accuracy | 98.181% |
| Illegal-move rate | 0.0871% (8 moves) |
| Conditional sizing-range error | 24.767% |

Against the unchanged seed-4099 baseline, the combined recipe reduced
validation loss by 12.46%, improved postflop mapped-action accuracy by 0.795
percentage points, and improved overall mapped-action accuracy by 3.442
points. The selected checkpoint is identified by SHA-256
`259b36a67cbb14b088e2d9cff3d7c9ac5ed742bf8cc289736cd169b6db509de9`.
Its identity is in `runs/pretrain-selected-v081-seed4099/run_identity.json`;
the candidate-specific evaluator config and reports are
`configs/evaluator_v1_pretrain_selected_seed4099.json` and
`reports/evaluator-v1-pretrain-selected-seed4099/`.

## Seed interpretation

Seed 4099 was used in the one-run candidate because it was the strongest
validation member of the unchanged baseline family. This is a pragmatic
candidate choice, not evidence that 4099 is intrinsically or transferably
better: seed affects initialization and sampler order, and its ranking can
change under the selected recipe.

For a scientific comparative claim, train the selected recipe at all three
paired seeds 1337, 2027, and 4099 and report their mean, sample standard
deviation, and grouped uncertainty. The seed-1337 member already exists as
`hp-drop0-v081-seed1337`; the completed seed-4099 run is one additional member,
not a substitute for replication.

The selected seed-4099 candidate did not access the held-out test. No new
held-out-test access is authorized by this record.
