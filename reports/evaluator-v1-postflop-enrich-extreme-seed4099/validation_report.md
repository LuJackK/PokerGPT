# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `a46ce0637b7c40d49309908483f6669f71a06a346e2fc369251771f5fc5d3d6a`
- Optimizer step: 250
- Seed: 4099
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.330392
- Joint decision-token top-3 accuracy: 0.550763
- Mapped action accuracy: 0.356645
- Mapped action top-2 accuracy: 0.529194
- Illegal-move rate: 0.007298
- Sizing-range error, overall: 0.615011
- Sizing-range error, conditional on aggressive-action correctness: 0.252621

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.623664 | 0.660014 | 0.024234 |
| PREFLOP | 6,161 | 0.198344 | 0.229184 | 0.000487 |
| RIVER | 685 | 0.528467 | 0.528467 | 0.011679 |
| TURN | 931 | 0.616541 | 0.616541 | 0.023631 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 161 | 0 | 1940 | 0 | 2723 |
| CHECK | 21 | 1352 | 0 | 152 | 0 |
| CALL | 115 | 0 | 807 | 0 | 57 |
| BET | 9 | 555 | 0 | 149 | 0 |
| RAISE | 17 | 23 | 294 | 0 | 805 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
