# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `7b9b1ce6c7bf1f6838fcfc3af5c44b716dda620a58fc390ff3ab656476bb6973`
- Optimizer step: 6500
- Seed: 4099
- Decisions: 17,679

## Primary metrics

- Joint decision-token accuracy: 0.758584
- Joint decision-token top-3 accuracy: 0.965892
- Mapped action accuracy: 0.777306
- Mapped action top-2 accuracy: 0.971831
- Illegal-move rate: 0.000962
- Sizing-range error, overall: 0.692030
- Sizing-range error, conditional on aggressive-action correctness: 0.229861

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,711 | 0.660273 | 0.675765 | 0.002951 |
| PREFLOP | 11,822 | 0.818220 | 0.842666 | 0.000000 |
| RIVER | 1,298 | 0.596302 | 0.596302 | 0.005393 |
| TURN | 1,848 | 0.635281 | 0.635281 | 0.001082 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8799 | 0 | 245 | 0 | 133 |
| CHECK | 8 | 2850 | 0 | 96 | 5 |
| CALL | 1164 | 0 | 653 | 0 | 125 |
| BET | 0 | 1195 | 0 | 171 | 0 |
| RAISE | 814 | 24 | 128 | 0 | 1269 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
