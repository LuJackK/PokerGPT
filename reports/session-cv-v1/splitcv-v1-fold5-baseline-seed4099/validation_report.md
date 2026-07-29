# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `f7d08ae72de7442d16045bde3ab028944988f40b82245497b28ce0534861bca4`
- Optimizer step: 7750
- Seed: 4099
- Decisions: 17,477

## Primary metrics

- Joint decision-token accuracy: 0.753047
- Joint decision-token top-3 accuracy: 0.968301
- Mapped action accuracy: 0.773188
- Mapped action top-2 accuracy: 0.973394
- Illegal-move rate: 0.001430
- Sizing-range error, overall: 0.723758
- Sizing-range error, conditional on aggressive-action correctness: 0.264463

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,731 | 0.643720 | 0.659465 | 0.002929 |
| PREFLOP | 11,770 | 0.811385 | 0.837383 | 0.000000 |
| RIVER | 1,220 | 0.585246 | 0.586885 | 0.012295 |
| TURN | 1,756 | 0.648633 | 0.649203 | 0.001139 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8897 | 0 | 225 | 0 | 111 |
| CHECK | 11 | 2737 | 0 | 93 | 5 |
| CALL | 1183 | 0 | 548 | 0 | 123 |
| BET | 5 | 1213 | 0 | 134 | 0 |
| RAISE | 844 | 27 | 124 | 0 | 1197 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
