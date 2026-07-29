# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `4fbbd3d86a3805951e3a97df2815bec7bfaa2e5fedec99ad5bf0d10c8c323285`
- Optimizer step: 8000
- Seed: 4099
- Decisions: 17,679

## Primary metrics

- Joint decision-token accuracy: 0.784773
- Joint decision-token top-3 accuracy: 0.967419
- Mapped action accuracy: 0.809944
- Mapped action top-2 accuracy: 0.977714
- Illegal-move rate: 0.002715
- Sizing-range error, overall: 0.602055
- Sizing-range error, conditional on aggressive-action correctness: 0.236954

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,711 | 0.659166 | 0.683880 | 0.013648 |
| PREFLOP | 11,822 | 0.857131 | 0.888682 | 0.000085 |
| RIVER | 1,298 | 0.591680 | 0.593991 | 0.007704 |
| TURN | 1,848 | 0.641775 | 0.642857 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8680 | 0 | 340 | 0 | 157 |
| CHECK | 9 | 2807 | 0 | 134 | 9 |
| CALL | 824 | 0 | 954 | 0 | 164 |
| BET | 4 | 1135 | 0 | 227 | 0 |
| RAISE | 351 | 25 | 208 | 0 | 1651 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
