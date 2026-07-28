# PokerGPT val evaluation

- Evaluator: `pokergpt-replay-evaluator-v1`
- Candidate checkpoint: `a9d3973f839577ad1bc22ff3b3ea9d037ffa86bd6c24a9591c830a07a59c47e9`
- Optimizer step: 7750
- Seed: 1337
- Decisions: 9,180

## Primary metrics

- Joint decision-token accuracy: 0.770479
- Joint decision-token top-3 accuracy: 0.970915
- Mapped action accuracy: 0.791176
- Mapped action top-2 accuracy: 0.980174
- Illegal-move rate: 0.000327
- Sizing-range error, overall: 0.677646
- Sizing-range error, conditional on aggressive-action correctness: 0.241423

## Per-street results

| Street | Decisions | Token accuracy | Action accuracy | Illegal rate |
|---|---:|---:|---:|---:|
| FLOP | 1,403 | 0.669280 | 0.681397 | 0.000713 |
| PREFLOP | 6,161 | 0.834605 | 0.862198 | 0.000000 |
| RIVER | 685 | 0.572263 | 0.576642 | 0.002920 |
| TURN | 931 | 0.644468 | 0.644468 | 0.000000 |

## Action confusion matrix

| Truth \ Predicted | FOLD | CHECK | CALL | BET | RAISE |
|---|---:|---:|---:|---:|---:|
| FOLD | 4675 | 0 | 88 | 0 | 61 |
| CHECK | 2 | 1473 | 0 | 44 | 6 |
| CALL | 581 | 0 | 328 | 0 | 70 |
| BET | 0 | 646 | 0 | 67 | 0 |
| RAISE | 349 | 9 | 61 | 0 | 720 |

This report contains aggregate results only. The held-out split was not used for evaluator development or checkpoint selection.
