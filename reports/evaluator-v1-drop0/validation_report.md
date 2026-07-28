# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `95738f3b2641b23e2d1dfcdcf0833a3286e4a58dfad06142bdbc64ebf1d20120`
- Optimizer step: 6000
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.791503
- Joint decision-token top-3 accuracy: 0.970915
- Mapped action accuracy: 0.816449
- Mapped action top-2 accuracy: 0.982244
- Illegal-move rate: 0.000654
- Sizing-range error, overall: 0.623650
- Sizing-range error, conditional on aggressive-action correctness: 0.247300

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.694227 | 0.708482 | 0.002138 |
| PREFLOP | 6,161 | 0.860737 | 0.894173 | 0.000000 |
| RIVER | 685 | 0.569343 | 0.570803 | 0.004380 |
| TURN | 931 | 0.643394 | 0.645542 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4573 | 0 | 181 | 0 | 70 |
| CHECK | 3 | 1470 | 0 | 38 | 14 |
| CALL | 379 | 0 | 526 | 0 | 74 |
| BET | 0 | 637 | 0 | 76 | 0 |
| RAISE | 183 | 6 | 100 | 0 | 850 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
