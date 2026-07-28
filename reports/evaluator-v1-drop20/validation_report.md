# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `28a905f3c33d08693c27203ebc003f656a7e72956f640dfd6a17efc45f0728ba`
- Optimizer step: 7750
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.754139
- Joint decision-token top-3 accuracy: 0.967865
- Mapped action accuracy: 0.776253
- Mapped action top-2 accuracy: 0.974401
- Illegal-move rate: 0.002614
- Sizing-range error, overall: 0.717063
- Sizing-range error, conditional on aggressive-action correctness: 0.279230

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.675695 | 0.695652 | 0.011404 |
| PREFLOP | 6,161 | 0.810907 | 0.839149 | 0.000000 |
| RIVER | 685 | 0.556204 | 0.557664 | 0.011679 |
| TURN | 931 | 0.642320 | 0.642320 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4700 | 0 | 61 | 0 | 63 |
| CHECK | 6 | 1442 | 0 | 58 | 19 |
| CALL | 648 | 0 | 257 | 0 | 74 |
| BET | 1 | 616 | 0 | 96 | 0 |
| RAISE | 468 | 7 | 33 | 0 | 631 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
