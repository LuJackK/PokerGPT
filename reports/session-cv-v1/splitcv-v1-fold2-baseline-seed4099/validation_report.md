# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `d2f9a2a5ae794e91df53e0c6ea883fe7bac88a552d4597d10f3935dcc5729a7c`
- Optimizer step: 7500
- Seed: 4099
- Decisions: 17,363

## Primary metrics

- Joint decision-token accuracy: 0.778610
- Joint decision-token top-3 accuracy: 0.967229
- Mapped action accuracy: 0.804872
- Mapped action top-2 accuracy: 0.976617
- Illegal-move rate: 0.000979
- Sizing-range error, overall: 0.587985
- Sizing-range error, conditional on aggressive-action correctness: 0.238743

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,718 | 0.656733 | 0.693157 | 0.000000 |
| PREFLOP | 11,684 | 0.846457 | 0.876070 | 0.000171 |
| RIVER | 1,244 | 0.581994 | 0.585209 | 0.012058 |
| TURN | 1,717 | 0.652301 | 0.656377 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8771 | 0 | 231 | 0 | 128 |
| CHECK | 11 | 2620 | 0 | 194 | 17 |
| CALL | 971 | 0 | 674 | 0 | 217 |
| BET | 5 | 1007 | 0 | 311 | 0 |
| RAISE | 489 | 22 | 96 | 0 | 1599 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
