# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `54a90eaf8305b7299f4193fa68fe62fed4bffcbc58be9179bd3177cb3b8af7fb`
- Optimizer step: 5000
- Seed: 4099
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.757190
- Joint decision-token top-3 accuracy: 0.966776
- Mapped action accuracy: 0.781046
- Mapped action top-2 accuracy: 0.975272
- Illegal-move rate: 0.003050
- Sizing-range error, overall: 0.691145
- Sizing-range error, conditional on aggressive-action correctness: 0.276865

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.667855 | 0.697790 | 0.017106 |
| PREFLOP | 6,161 | 0.817400 | 0.842396 | 0.000162 |
| RIVER | 685 | 0.570803 | 0.591241 | 0.002920 |
| TURN | 931 | 0.630505 | 0.640172 | 0.001074 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4552 | 0 | 150 | 0 | 122 |
| CHECK | 3 | 1420 | 0 | 96 | 6 |
| CALL | 532 | 0 | 407 | 0 | 40 |
| BET | 0 | 554 | 0 | 159 | 0 |
| RAISE | 406 | 12 | 89 | 0 | 632 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
