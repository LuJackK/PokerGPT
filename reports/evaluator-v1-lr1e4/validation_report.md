# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `787c711eb9be9ee1ee6bec098f43b662eb135a022a734db76a8af76fa24b7b54`
- Optimizer step: 7750
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.770697
- Joint decision-token top-3 accuracy: 0.969172
- Mapped action accuracy: 0.792810
- Mapped action top-2 accuracy: 0.979521
- Illegal-move rate: 0.000980
- Sizing-range error, overall: 0.661447
- Sizing-range error, conditional on aggressive-action correctness: 0.244578

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.677833 | 0.699216 | 0.001426 |
| PREFLOP | 6,161 | 0.834929 | 0.862685 | 0.000000 |
| RIVER | 685 | 0.562044 | 0.563504 | 0.010219 |
| TURN | 931 | 0.639098 | 0.640172 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4677 | 0 | 75 | 0 | 72 |
| CHECK | 5 | 1470 | 0 | 42 | 8 |
| CALL | 597 | 0 | 301 | 0 | 81 |
| BET | 2 | 620 | 0 | 91 | 0 |
| RAISE | 331 | 8 | 61 | 0 | 739 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
