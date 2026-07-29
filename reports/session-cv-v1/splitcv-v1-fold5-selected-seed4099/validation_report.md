# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1-session-cv-validation`
- Candidate checkpoint: `7669b1a8aedc64ca89fc504fa3a77b95f7e44b9341c2bae969edd5e3b874bb46`
- Optimizer step: 7000
- Seed: 4099
- Decisions: 17,477

## Primary metrics

- Joint decision-token accuracy: 0.787435
- Joint decision-token top-3 accuracy: 0.970762
- Mapped action accuracy: 0.811810
- Mapped action top-2 accuracy: 0.980374
- Illegal-move rate: 0.000687
- Sizing-range error, overall: 0.622743
- Sizing-range error, conditional on aggressive-action correctness: 0.241634

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 2,731 | 0.650311 | 0.668253 | 0.002197 |
| PREFLOP | 11,770 | 0.858879 | 0.890314 | 0.000000 |
| RIVER | 1,220 | 0.600820 | 0.604918 | 0.004918 |
| TURN | 1,756 | 0.651481 | 0.652620 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 8872 | 0 | 233 | 0 | 128 |
| CHECK | 6 | 2738 | 0 | 91 | 11 |
| CALL | 858 | 0 | 815 | 0 | 181 |
| BET | 1 | 1192 | 0 | 159 | 0 |
| RAISE | 399 | 19 | 170 | 0 | 1604 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
