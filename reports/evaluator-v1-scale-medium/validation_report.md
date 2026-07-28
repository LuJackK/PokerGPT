# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `9fcb6f0a081491cd2d8c53218df09c9ac455dd4708b63a7c9c01bbc6a31d9db1`
- Optimizer step: 6500
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.788017
- Joint decision-token top-3 accuracy: 0.969608
- Mapped action accuracy: 0.811111
- Mapped action top-2 accuracy: 0.982680
- Illegal-move rate: 0.001525
- Sizing-range error, overall: 0.618790
- Sizing-range error, conditional on aggressive-action correctness: 0.230937

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.676408 | 0.689950 | 0.007128 |
| PREFLOP | 6,161 | 0.860575 | 0.891576 | 0.000162 |
| RIVER | 685 | 0.563504 | 0.564964 | 0.004380 |
| TURN | 931 | 0.641246 | 0.642320 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4604 | 0 | 147 | 0 | 73 |
| CHECK | 5 | 1472 | 0 | 42 | 6 |
| CALL | 435 | 0 | 452 | 0 | 92 |
| BET | 0 | 644 | 0 | 69 | 0 |
| RAISE | 201 | 8 | 81 | 0 | 849 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
