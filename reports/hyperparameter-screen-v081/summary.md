# PokerGPT v0.8.1 learning-rate, dropout, and weight-decay screen

Date: 2026-07-28

All runs used the baseline-size 10.8M-parameter model, seed 1337, CUDA BF16,
complete trajectories, `64 x 2` batching, and the full 8,000-step schedule.
Checkpoint selection used minimum trainer validation loss. Replay-aware results
cover all 9,180 validation decisions. The held-out test split was not accessed.

## Learning-rate screen

| Peak / minimum LR | Run | Best step | Validation loss | Postflop action accuracy | Overall action accuracy | Illegal rate | Conditional sizing error |
|---|---|---:|---:|---:|---:|---:|---:|
| `1e-4 / 1e-5` | `hp-lr1e4-v081-seed1337` | 7,750 | 0.616898 | 65.022% | 79.281% | 0.0980% | 24.458% |
| `3e-4 / 3e-5` | `baseline-v081-seed1337` | 7,750 | 0.679179 | 63.332% | 77.320% | 0.0871% | 24.401% |
| `6e-4 / 6e-5` | `hp-lr6e4-v081-seed1337` | 7,750 | 0.681213 | 63.597% | 77.190% | 0.0436% | 23.913% |

Selected: `1e-4 / 1e-5`. Relative to the baseline center, it improved the
primary metric by 1.690 percentage points and validation loss by 9.17%.
Overall accuracy improved by 1.961 points, the illegal rate increased by only
0.0109 points, and conditional sizing error was effectively unchanged
(+0.057 points). It satisfies the preregistered advancement rule and all
guardrails.

## Dropout screen at selected learning rate

| Dropout | Run | Best step | Validation loss | Postflop action accuracy | Overall action accuracy | Illegal rate | Conditional sizing error |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `hp-drop0-v081-seed1337` | 6,000 | 0.557760 | 65.783% | 81.645% | 0.0654% | 24.730% |
| `0.1` | `hp-lr1e4-v081-seed1337` | 7,750 | 0.616898 | 65.022% | 79.281% | 0.0980% | 24.458% |
| `0.2` | `hp-drop20-v081-seed1337` | 7,750 | 0.671863 | 64.790% | 77.625% | 0.2614% | 27.923% |

Selected: dropout `0`. Relative to dropout `0.1`, it improved postflop action
accuracy by 0.762 percentage points, overall accuracy by 2.364 points, and
validation loss by 9.59%. The illegal rate decreased by 0.0327 points.
Conditional sizing error increased by 0.272 points, which is small and is
reported as required. The candidate advances on the validation-loss rule even
though its postflop gain alone is below one point.

Dropout `0.2` did not advance: it was worse on the primary metric and
validation loss, its overall action accuracy fell by 1.656 points relative to
the center, and its conditional sizing error increased by 3.465 points.

## Training diagnostics

| Run | Mean train throughput after warmup | Peak PyTorch CUDA allocation | 250-step train/validation loss gap at selected step |
|---|---:|---:|---:|
| `hp-lr1e4-v081-seed1337` | 152,970 tokens/s | 1.639 GiB | +0.0090 |
| `baseline-v081-seed1337` | 155,617 tokens/s | 1.642 GiB | +0.0400 |
| `hp-lr6e4-v081-seed1337` | 149,003 tokens/s | 1.642 GiB | +0.0207 |
| `hp-drop0-v081-seed1337` | 157,884 tokens/s | 1.572 GiB | +0.0303 |
| `hp-drop20-v081-seed1337` | 149,584 tokens/s | 1.642 GiB | -0.0030 |
| `hp-wd001-v081-seed1337` | 160,420 tokens/s | 1.572 GiB | +0.0539 |

The gap uses mean train loss over the final 250 optimizer steps ending at the
selected checkpoint, subtracted from full validation loss. It is a diagnostic,
not a selection metric.

The `1e-4` process was interrupted after logging step 2,480 and resumed from
its atomic step-2,250 `latest.pt`. The restored optimizer, scheduler, sampler,
RNG, and counter state completed normally. Its metrics log retains the
pre-resume orphan window as an audit trail; checkpoint and replay results use
the completed resumed trajectory.

## Weight-decay screen at selected learning rate and dropout

| Weight decay | Run | Best step | Validation loss | Postflop action accuracy | Overall action accuracy | Illegal rate | Conditional sizing error |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0.1` | `hp-drop0-v081-seed1337` | 6,000 | 0.557760 | 65.783% | 81.645% | 0.0654% | 24.730% |
| `0.01` | `hp-wd001-v081-seed1337` | 6,500 | 0.562894 | 65.717% | 81.917% | 0.1089% | 24.470% |

Selected: weight decay `0.1`. The `0.01` candidate lost 0.066 percentage
points on the primary metric and increased validation loss by 0.92%. Its
overall accuracy improved by 0.272 points and conditional sizing error
improved by 0.260 points, while its illegal rate increased by 0.0436 points;
all guardrails remained satisfied. It does not meet either advancement rule,
so the paired center remains selected.

## Selected recipe

The selected baseline-size recipe is peak/minimum learning rate
`1e-4 / 1e-5`, dropout `0`, and weight decay `0.1`. No multi-seed comparative
claim is made from these seed-1337 screens.
