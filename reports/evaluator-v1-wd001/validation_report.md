# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `984c5a22701fae054c7a5f951fecfb3f2544792546c7eeb6bbe78da83926689b`
- Optimizer step: 6500
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.794009
- Joint decision-token top-3 accuracy: 0.971351
- Mapped action accuracy: 0.819172
- Mapped action top-2 accuracy: 0.982789
- Illegal-move rate: 0.001089
- Sizing-range error, overall: 0.615011
- Sizing-range error, conditional on aggressive-action correctness: 0.244703

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.683535 | 0.703493 | 0.004989 |
| PREFLOP | 6,161 | 0.866418 | 0.898555 | 0.000000 |
| RIVER | 685 | 0.566423 | 0.570803 | 0.004380 |
| TURN | 931 | 0.648765 | 0.650913 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4621 | 0 | 129 | 0 | 74 |
| CHECK | 3 | 1477 | 0 | 43 | 2 |
| CALL | 412 | 0 | 478 | 0 | 89 |
| BET | 0 | 628 | 0 | 85 | 0 |
| RAISE | 192 | 10 | 78 | 0 | 859 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
