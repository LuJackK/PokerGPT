# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `89a30391f36c488bf4a829b8e5a4eca3bfb69ea17267bab0668ccfcd4a04227a`
- Optimizer step: 6000
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.780283
- Joint decision-token top-3 accuracy: 0.967974
- Mapped action accuracy: 0.808932
- Mapped action top-2 accuracy: 0.980174
- Illegal-move rate: 0.001089
- Sizing-range error, overall: 0.610151
- Sizing-range error, conditional on aggressive-action correctness: 0.267005

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.669993 | 0.697078 | 0.005702 |
| PREFLOP | 6,161 | 0.848726 | 0.884921 | 0.000000 |
| RIVER | 685 | 0.569343 | 0.569343 | 0.002920 |
| TURN | 931 | 0.648765 | 0.650913 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4591 | 0 | 161 | 0 | 72 |
| CHECK | 3 | 1420 | 0 | 74 | 28 |
| CALL | 446 | 0 | 430 | 0 | 103 |
| BET | 0 | 599 | 0 | 114 | 0 |
| RAISE | 174 | 3 | 91 | 0 | 871 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
