# Pluribus-named-hero-only seed-4099 training summary

## Experiment

- Run: `pluribus-hero-only-v1-seed4099`
- Dataset: `pluribus_6max_100bb_pluribus_hero_only_v1`
- Seed: 4099
- Model: 6 layers, 6 heads, 384-dimensional embeddings, dropout 0
- Optimizer: AdamW, weight decay 0.1
- Learning rate: cosine `1e-4` to `1e-5`, 400-step warmup
- Batch: 64 complete trajectories with two-step accumulation
- Schedule: 8,000 optimizer steps
- Runtime: CUDA BF16 on NVIDIA RTX A4000

## Training outcome

The compute-matched run completed all 8,000 steps in 341.77 seconds. Peak
PyTorch CUDA allocation was 1.44 GiB. Validation loss selected `best.pt` at
step 2,000 with loss 0.807628. The final step-8,000 validation loss was
2.440574, while the contemporaneous training loss was 0.010822 and training
decision accuracy was 0.995692. This large train/validation divergence is
direct evidence of overfitting under the 8,000-step schedule on the smaller
named-hero corpus.

## Replay-aware Pluribus-only validation

The frozen replay-aware evaluator scored `best.pt` on all 1,511 Pluribus
validation decisions:

- joint decision-token accuracy: 0.720715;
- mapped-action accuracy: 0.752482;
- mapped-action top-2 accuracy: 0.967571;
- postflop mapped-action accuracy: 0.642259 across 478 decisions;
- illegal-move rate: 0.003309, or 5 moves;
- conditional sizing-range error: 0.390244.

The held-out test split was not evaluated with the model. Human-perspective
validation was not run because it is a transfer diagnostic rather than the
primary evaluation for this experiment.

## Identity

- Best checkpoint SHA-256:
  `1e0353e89be1c058c8647297480d3e3920f121d8d71c4ca0c5ce804348f09939`
- Dataset fingerprint:
  `edd478974e98b92bb641346df3bc7b9ef05a4e814e41c8df6fe658625e765a2d`
- Artifact bundle SHA-256:
  `db95109893f800a0db260a8e7a93b717fb64dc96ee75e0a186c6c178232e2d5f`

This single run is a compute-matched descriptive comparison. It does not by
itself distinguish learning Pluribus from reduced-data effects; equally sized
human-only and mixed-player controls remain required.
