# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `25dd1af58627b190e019c79c78859040ab87e907fd1318edf75f76f67e7d4720`
- Optimizer step: 4500
- Seed: 2027
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.757407
- Joint decision-token top-3 accuracy: 0.966340
- Mapped action accuracy: 0.773203
- Mapped action top-2 accuracy: 0.975817
- Illegal-move rate: 0.000436
- Sizing-range error, overall: 0.722462
- Sizing-range error, conditional on aggressive-action correctness: 0.220030

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.664291 | 0.678546 | 0.000000 |
| PREFLOP | 6,161 | 0.817562 | 0.837202 | 0.000000 |
| RIVER | 685 | 0.563504 | 0.566423 | 0.005839 |
| TURN | 931 | 0.642320 | 0.644468 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4635 | 0 | 138 | 0 | 51 |
| CHECK | 3 | 1473 | 0 | 48 | 1 |
| CALL | 594 | 0 | 331 | 0 | 54 |
| BET | 0 | 648 | 0 | 65 | 0 |
| RAISE | 456 | 12 | 77 | 0 | 594 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
