# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `dc0d65070dccaba7c519976480207e237d08e983df80e4fc11f1babe6475f4e9`
- Optimizer step: 7500
- Seed: 4099
- Decisions: 17,363

## Primary metrics

- Joint decision-token accuracy: 0.786903
- Joint decision-token top-3 accuracy: 0.968439
- Mapped action accuracy: 0.810171
- Mapped action top-2 accuracy: 0.978402
- Illegal-move rate: 0.000518
- Sizing-range error, overall: 0.592236
- Sizing-range error, conditional on aggressive-action correctness: 0.219208

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,718 | 0.663723 | 0.689478 | 0.000000 |
| PREFLOP | 11,684 | 0.855358 | 0.883602 | 0.000257 |
| RIVER | 1,244 | 0.594051 | 0.596463 | 0.004019 |
| TURN | 1,717 | 0.655795 | 0.656377 | 0.000582 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8698 | 0 | 311 | 0 | 121 |
| CHECK | 5 | 2680 | 0 | 150 | 7 |
| CALL | 821 | 0 | 846 | 0 | 195 |
| BET | 2 | 1075 | 0 | 246 | 0 |
| RAISE | 408 | 28 | 173 | 0 | 1597 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
