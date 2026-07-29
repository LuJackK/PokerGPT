# Session-grouped split robustness

Five-fold validation over the 9,500 non-test hands. The original four test session groups were locked and were not evaluated.

## Per-fold results

| Fold | Recipe | Best step | Validation loss | Overall action | Postflop action | Illegal moves | Conditional sizing error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | baseline | 6,750 | 0.665295 | 77.768% | 64.003% | 12 | 24.514% |
| 1 | selected | 6,750 | 0.591763 | 80.781% | 64.823% | 14 | 24.741% |
| 2 | baseline | 7,500 | 0.607702 | 80.487% | 65.839% | 17 | 23.874% |
| 2 | selected | 7,500 | 0.597792 | 81.017% | 65.909% | 9 | 21.921% |
| 3 | baseline | 7,750 | 0.673401 | 77.762% | 63.904% | 7 | 26.917% |
| 3 | selected | 7,750 | 0.584303 | 81.095% | 65.368% | 18 | 24.387% |
| 4 | baseline | 6,500 | 0.663632 | 77.731% | 64.538% | 17 | 22.986% |
| 4 | selected | 8,000 | 0.590817 | 80.994% | 65.102% | 48 | 23.695% |
| 5 | baseline | 7,750 | 0.672538 | 77.319% | 64.079% | 25 | 26.446% |
| 5 | selected | 7,000 | 0.575393 | 81.181% | 64.990% | 12 | 24.163% |

## Across-fold comparison

| Metric | Baseline mean (SD) | Selected mean (SD) | Selected - baseline |
|---|---:|---:|---:|
| Validation loss | 0.656514 (0.027624) | 0.588013 (0.008523) | -0.068500 |
| Overall mapped-action accuracy | 78.213% (1.285%) | 81.014% (0.149%) | +2.800% |
| Postflop mapped-action accuracy | 64.473% (0.802%) | 65.239% (0.424%) | +0.766% |
| Illegal-move rate | 0.089% (0.038%) | 0.116% (0.089%) | +0.026% |
| Conditional sizing-range error | 24.948% (1.682%) | 23.782% (1.107%) | -1.166% |

Training throughput and elapsed time are intentionally omitted because other GPU workloads overlapped part of this suite.
