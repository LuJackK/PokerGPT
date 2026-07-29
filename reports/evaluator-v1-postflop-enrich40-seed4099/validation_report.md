# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `e584aa94701233f6b37af30a8e15c1f212cef2b78d6e25c282cefd6ab5341c1f`
- Optimizer step: 7000
- Seed: 4099
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.791176
- Joint decision-token top-3 accuracy: 0.969499
- Mapped action accuracy: 0.819826
- Mapped action top-2 accuracy: 0.980610
- Illegal-move rate: 0.002505
- Sizing-range error, overall: 0.585313
- Sizing-range error, conditional on aggressive-action correctness: 0.255092

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.669993 | 0.707056 | 0.015681 |
| PREFLOP | 6,161 | 0.865282 | 0.898718 | 0.000000 |
| RIVER | 685 | 0.570803 | 0.573723 | 0.001460 |
| TURN | 931 | 0.645542 | 0.648765 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4548 | 0 | 200 | 0 | 76 |
| CHECK | 2 | 1383 | 0 | 137 | 3 |
| CALL | 364 | 0 | 564 | 0 | 51 |
| BET | 0 | 530 | 0 | 183 | 0 |
| RAISE | 156 | 8 | 127 | 0 | 848 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
