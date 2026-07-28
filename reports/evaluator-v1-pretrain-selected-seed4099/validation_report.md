# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `259b36a67cbb14b088e2d9cff3d7c9ac5ed742bf8cc289736cd169b6db509de9`
- Optimizer step: 7500
- Seed: 4099
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.789869
- Joint decision-token top-3 accuracy: 0.971133
- Mapped action accuracy: 0.815904
- Mapped action top-2 accuracy: 0.981808
- Illegal-move rate: 0.000871
- Sizing-range error, overall: 0.607991
- Sizing-range error, conditional on aggressive-action correctness: 0.247668

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.669993 | 0.695652 | 0.003564 |
| PREFLOP | 6,161 | 0.863658 | 0.895958 | 0.000000 |
| RIVER | 685 | 0.570803 | 0.573723 | 0.004380 |
| TURN | 931 | 0.643394 | 0.645542 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4618 | 0 | 131 | 0 | 75 |
| CHECK | 1 | 1426 | 0 | 97 | 1 |
| CALL | 405 | 0 | 481 | 0 | 93 |
| BET | 2 | 590 | 0 | 121 | 0 |
| RAISE | 198 | 8 | 89 | 0 | 844 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
