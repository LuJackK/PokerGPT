# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `fac9b0d30f52c9017a7a4c503cf256f56f9053d52e6a7cfc87a04fa7579fccb1`
- Optimizer step: 7750
- Seed: 4099
- Decisions: 17,128

## Primary metrics

- Joint decision-token accuracy: 0.786548
- Joint decision-token top-3 accuracy: 0.969057
- Mapped action accuracy: 0.810953
- Mapped action top-2 accuracy: 0.980792
- Illegal-move rate: 0.001051
- Sizing-range error, overall: 0.625108
- Sizing-range error, conditional on aggressive-action correctness: 0.243874

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,627 | 0.665017 | 0.678721 | 0.003807 |
| PREFLOP | 11,662 | 0.852255 | 0.884668 | 0.000000 |
| RIVER | 1,152 | 0.611111 | 0.613715 | 0.005208 |
| TURN | 1,687 | 0.641375 | 0.641968 | 0.001186 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8779 | 0 | 227 | 0 | 149 |
| CHECK | 5 | 2643 | 0 | 82 | 1 |
| CALL | 882 | 0 | 754 | 0 | 149 |
| BET | 4 | 1136 | 0 | 157 | 0 |
| RAISE | 417 | 29 | 157 | 0 | 1557 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
