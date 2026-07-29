# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `20925845a638720580ca90ffba7a13a740f0b3a5baf85cef08d3167fa0e104a9`
- Optimizer step: 6750
- Seed: 4099
- Decisions: 17,295

## Primary metrics

- Joint decision-token accuracy: 0.759468
- Joint decision-token top-3 accuracy: 0.967389
- Mapped action accuracy: 0.777681
- Mapped action top-2 accuracy: 0.973634
- Illegal-move rate: 0.000694
- Sizing-range error, overall: 0.721024
- Sizing-range error, conditional on aggressive-action correctness: 0.245136

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,628 | 0.657534 | 0.665525 | 0.000381 |
| PREFLOP | 11,689 | 0.818804 | 0.843699 | 0.000000 |
| RIVER | 1,202 | 0.594842 | 0.595674 | 0.007488 |
| TURN | 1,776 | 0.631194 | 0.632320 | 0.001126 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8802 | 0 | 230 | 0 | 115 |
| CHECK | 10 | 2765 | 0 | 53 | 5 |
| CALL | 1067 | 0 | 598 | 0 | 173 |
| BET | 2 | 1245 | 0 | 77 | 0 |
| RAISE | 819 | 39 | 87 | 0 | 1208 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
