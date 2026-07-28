# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `bdf5ea8d2f33608adfbc82cda7dc408ac21c91536e553ea8f21d731ca8e9a7bd`
- Optimizer step: 7750
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.753922
- Joint decision-token top-3 accuracy: 0.967102
- Mapped action accuracy: 0.771895
- Mapped action top-2 accuracy: 0.972876
- Illegal-move rate: 0.000436
- Sizing-range error, overall: 0.716523
- Sizing-range error, conditional on aggressive-action correctness: 0.239130

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.658589 | 0.671418 | 0.000000 |
| PREFLOP | 6,161 | 0.814640 | 0.838500 | 0.000162 |
| RIVER | 685 | 0.562044 | 0.562044 | 0.004380 |
| TURN | 931 | 0.636950 | 0.636950 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4725 | 0 | 50 | 0 | 49 |
| CHECK | 4 | 1464 | 0 | 32 | 25 |
| CALL | 713 | 0 | 207 | 0 | 59 |
| BET | 0 | 657 | 0 | 56 | 0 |
| RAISE | 473 | 4 | 28 | 0 | 634 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
