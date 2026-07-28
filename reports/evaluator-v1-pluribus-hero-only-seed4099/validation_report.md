# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `1e0353e89be1c058c8647297480d3e3920f121d8d71c4ca0c5ce804348f09939`
- Optimizer step: 2000
- Seed: 4099
- Decisions: 1,511

## Primary metrics

- Joint decision-token accuracy: 0.720715
- Joint decision-token top-3 accuracy: 0.949040
- Mapped action accuracy: 0.752482
- Mapped action top-2 accuracy: 0.967571
- Illegal-move rate: 0.003309
- Sizing-range error, overall: 0.756494
- Sizing-range error, conditional on aggressive-action correctness: 0.390244

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 238 | 0.659664 | 0.701681 | 0.000000 |
| PREFLOP | 1,033 | 0.774443 | 0.803485 | 0.000000 |
| RIVER | 98 | 0.510204 | 0.540816 | 0.040816 |
| TURN | 142 | 0.577465 | 0.612676 | 0.007042 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 747 | 0 | 30 | 0 | 12 |
| CHECK | 4 | 202 | 0 | 31 | 3 |
| CALL | 102 | 0 | 65 | 0 | 7 |
| BET | 1 | 68 | 0 | 44 | 0 |
| RAISE | 91 | 2 | 23 | 0 | 79 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
