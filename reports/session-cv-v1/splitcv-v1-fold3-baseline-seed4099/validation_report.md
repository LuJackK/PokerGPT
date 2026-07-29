# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `815281f98e7dacb4e761e1c0bf732b18ab1410c53a3d4c63b3d1693e9918c1b4`
- Optimizer step: 7750
- Seed: 4099
- Decisions: 17,128

## Primary metrics

- Joint decision-token accuracy: 0.756714
- Joint decision-token top-3 accuracy: 0.968414
- Mapped action accuracy: 0.777616
- Mapped action top-2 accuracy: 0.975420
- Illegal-move rate: 0.000409
- Sizing-range error, overall: 0.718831
- Sizing-range error, conditional on aggressive-action correctness: 0.269173

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,627 | 0.643700 | 0.655881 | 0.000000 |
| PREFLOP | 11,662 | 0.814783 | 0.842566 | 0.000000 |
| RIVER | 1,152 | 0.597222 | 0.598958 | 0.006076 |
| TURN | 1,687 | 0.640190 | 0.640190 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8921 | 0 | 121 | 0 | 113 |
| CHECK | 5 | 2630 | 0 | 93 | 3 |
| CALL | 1226 | 0 | 438 | 0 | 121 |
| BET | 2 | 1161 | 0 | 134 | 0 |
| RAISE | 860 | 25 | 79 | 0 | 1196 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
