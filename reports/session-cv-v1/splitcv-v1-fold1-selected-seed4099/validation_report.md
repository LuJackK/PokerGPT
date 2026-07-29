# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `91d2b8bea958a00f9d3bc5a17a1a05da130459d11391130607eaf1af611357fb`
- Optimizer step: 6750
- Seed: 4099
- Decisions: 17,295

## Primary metrics

- Joint decision-token accuracy: 0.784331
- Joint decision-token top-3 accuracy: 0.969008
- Mapped action accuracy: 0.807806
- Mapped action top-2 accuracy: 0.980515
- Illegal-move rate: 0.000809
- Sizing-range error, overall: 0.644809
- Sizing-range error, conditional on aggressive-action correctness: 0.247410

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,628 | 0.675419 | 0.685693 | 0.000761 |
| PREFLOP | 11,689 | 0.852340 | 0.884336 | 0.000000 |
| RIVER | 1,202 | 0.582363 | 0.584027 | 0.008319 |
| TURN | 1,776 | 0.634572 | 0.636261 | 0.001126 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8743 | 0 | 284 | 0 | 120 |
| CHECK | 8 | 2755 | 0 | 56 | 14 |
| CALL | 822 | 0 | 832 | 0 | 184 |
| BET | 3 | 1210 | 0 | 111 | 0 |
| RAISE | 448 | 36 | 139 | 0 | 1530 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
