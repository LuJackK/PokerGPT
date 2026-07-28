# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `aa6d9a88c116b716d312382523e735d194673e2458589d693865f66a7a419e4d`
- Optimizer step: 6500
- Seed: 4099
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.760566
- Joint decision-token top-3 accuracy: 0.968954
- Mapped action accuracy: 0.781481
- Mapped action top-2 accuracy: 0.975272
- Illegal-move rate: 0.000327
- Sizing-range error, overall: 0.706263
- Sizing-range error, conditional on aggressive-action correctness: 0.260870

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.672131 | 0.687812 | 0.000000 |
| PREFLOP | 6,161 | 0.821620 | 0.848564 | 0.000000 |
| RIVER | 685 | 0.559124 | 0.562044 | 0.004380 |
| TURN | 931 | 0.638024 | 0.640172 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4649 | 0 | 123 | 0 | 52 |
| CHECK | 3 | 1467 | 0 | 38 | 17 |
| CALL | 587 | 0 | 322 | 0 | 70 |
| BET | 0 | 642 | 0 | 71 | 0 |
| RAISE | 410 | 7 | 57 | 0 | 665 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
