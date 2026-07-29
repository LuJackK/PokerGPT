# Postflop enrichment ladder v1

## Outcome

The three seed-4099, compute-matched enrichment arms are complete. Moderate
40% enrichment produced a small postflop validation gain without harming
preflop or overall action accuracy. It did not satisfy the preregistered
advancement threshold. Stronger filtering was harmful, and the
postflop-actor-only extreme collapsed on the natural validation distribution.

| Training cohort | Train trajectories | Train decisions | Postflop share | Best step | Best val loss | Preflop action | Postflop action | Overall action | Illegal rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural control | 50,112 | 77,762 | 32.53% | 7,500 | 0.570469 | 0.895958 | 0.652534 | 0.815904 | 0.000871 |
| 40% | 36,090 | 63,240 | 40.00% | 7,000 | 0.568653 | 0.898718 | 0.658827 | 0.819826 | 0.002505 |
| 50% | 23,866 | 50,592 | 50.00% | 5,000 | 0.670645 | 0.842396 | 0.655846 | 0.781046 | 0.003050 |
| Postflop actors only | 9,512 | 35,775 | 70.71% | 250 | 3.302105 | 0.229184 | 0.616761 | 0.356645 | 0.007298 |

Relative to the natural seed-4099 control:

- 40% changed postflop action accuracy by +0.629 percentage points, preflop by
  +0.276 points, overall action accuracy by +0.392 points, and validation loss
  by -0.32%. Illegal moves increased from 8 to 23, an absolute rate increase
  of 0.163 percentage points. Conditional sizing-range error worsened from
  0.247668 to 0.255092.
- 50% changed postflop action accuracy by +0.331 points but preflop by -5.356
  points and overall action accuracy by -3.486 points. It produced 28 illegal
  moves and conditional sizing-range error 0.276865.
- The extreme changed postflop action accuracy by -3.577 points, preflop by
  -66.677 points, and overall action accuracy by -45.926 points. It produced
  67 illegal moves. Its step-8,000 natural-validation loss was 6.135055.

## Dataset construction

All cohorts were derived directly from the validated v0.8.1 training binaries.
`CURRENT_BOARD` is an exact marker of a hero postflop decision under the locked
token contract, so no source ZIP pass was needed. Every cohort retains all
9,512 postflop-actor trajectories and all 25,296 postflop training decisions.
The 40% and 50% cohorts add a stable, nested hash-ordered prefix of
preflop-only trajectories. Complete trajectories remain indivisible.

The builder proves every output trajectory byte-for-byte against its source
trajectory. The validation binaries are byte-identical to the natural
validation split. Test binaries are intentionally absent from all three
derived datasets, and the held-out test was not accessed.

## Training and exposure

Every arm used the selected 10.8M model, seed 4099, peak/minimum learning rate
`1e-4 / 1e-5`, dropout 0, AdamW weight decay 0.1, 400 warmup steps,
deterministic CUDA BF16, `64 x 2` complete-trajectory batching, and 8,000
optimizer steps.

The fixed update budget implies more repeated exposure as the cohort shrinks:

| Cohort | Trajectory epochs | Decision epochs |
|---|---:|---:|
| Natural | 20.43 | 20.43 |
| 40% | 28.37 | 28.38 |
| 50% | 42.90 | 42.90 |
| Extreme | 107.38 | 107.40 |

The 50% run was interrupted after an atomic step-250 checkpoint when another
workspace training job was detected, then resumed with model, optimizer,
scheduler, sampler cursor, counters, and RNG state restored. Other
cross-validation jobs shared the GPU during portions of all three runs.
Deterministic model results and checkpoint identities remain valid, but wall
time and throughput are deliberately excluded from comparison.

## Decision

The 40% arm is inconclusive and does not advance. Its +0.629-point postflop
gain is close to one sample standard deviation of the completed baseline seed
family (0.601 points), but it is below the preregistered +1.0-point threshold.
Its validation-loss improvement is also below the 1% alternative threshold.
It stayed inside the overall-accuracy and absolute illegality guardrails, but
conditional sizing worsened.

The 50% and extreme arms are rejected. They show that selecting trajectories
because the hero later acts postflop changes the preflop policy distribution;
at strong enrichment this future-outcome conditioning dominates any benefit
from additional postflop exposure. A future postflop-focused experiment should
prefer trajectory oversampling or street-aware loss weighting, both derived
from training data only, while retaining the natural trajectory population.
The 40% result should receive paired seeds only if it is needed as a direct
comparison to such an unconditioned method.

## Exact identities

| Arm | Best checkpoint SHA-256 | Dataset fingerprint | Bundle SHA-256 |
|---|---|---|---|
| 40% | `e584aa94701233f6b37af30a8e15c1f212cef2b78d6e25c282cefd6ab5341c1f` | `25359db162036f5958de9a6df9390ae9ff3ababd4051c10fbfd809356457dbad` | `e86137c4353bc5f4e83665dd0f5e66c6b24e20718addd382d848c092ce1e07bc` |
| 50% | `54a90eaf8305b7299f4193fa68fe62fed4bffcbc58be9179bd3177cb3b8af7fb` | `208811457eacb804130c534932191658ec1ca04ca8a0ad23f1db8ef32379554b` | `0c47065be52920dc6741b7614f0fe8cb123176198b3916cebe705cfd18c1aded` |
| Extreme | `a46ce0637b7c40d49309908483f6669f71a06a346e2fc369251771f5fc5d3d6a` | `ffab75bf5595dfee048234044fb70ceeddf259fc45d2b4af41599349a3e675f4` | `269674e3239baadfc49a5a32ba7bdcde0d19c0db233590c9bd9559ed2836528c` |

Exact replay reports are under
`reports/evaluator-v1-postflop-enrich40-seed4099/`,
`reports/evaluator-v1-postflop-enrich50-seed4099/`, and
`reports/evaluator-v1-postflop-enrich-extreme-seed4099/`.
