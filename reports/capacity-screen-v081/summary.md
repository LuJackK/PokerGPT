# PokerGPT v0.8.1 capacity screen

Date: 2026-07-28

The seed-1337 capacity screen compared the existing 10.8M selected-recipe
center with new 3.3M, 25.4M, and 85.3M models. Every run used the same v0.8.1
train/validation artifacts, complete trajectories, CUDA BF16, deterministic
`64 x 2` batching, 8,000-step cosine schedule, peak/minimum learning rate
`1e-4 / 1e-5`, dropout `0`, and weight decay `0.1`. Only layer count, head
count, and embedding width changed. The held-out test split was not accessed.

The 85.3M candidate first passed a 50-step throughput and memory smoke using
the unchanged `64 x 2` batch. Its smoke peak was 4.752 GiB. The full run later
observed longer batches and reached a 6.642 GiB peak, still well within the
RTX A4000's 16 GB capacity.

## Results

Replay-aware results cover all 9,180 validation decisions. Throughput is the
mean training token rate after the 400-step warmup. Peak memory is the maximum
PyTorch CUDA allocation observed over the complete training run. Checkpoint
size includes the resumable optimizer and scheduler state, so it is not an
inference-only artifact size.

| Model | Parameters | Best step | Validation loss | Postflop action accuracy | Overall action accuracy | Illegal rate | Conditional sizing error | Tokens/s | Peak CUDA | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 3,256,832 | 7,750 | 0.628454 | 64.624% | 79.118% | 0.0327% | 24.142% | 245,316 | 0.731 GiB | 37.3 MiB |
| Selected center | 10,785,024 | 6,000 | 0.557760 | 65.783% | 81.645% | 0.0654% | 24.730% | 157,935 | 1.572 GiB | 123.5 MiB |
| Medium | 25,392,128 | 6,500 | 0.577291 | 64.690% | 81.111% | 0.1525% | 23.094% | 97,716 | 2.807 GiB | 290.7 MiB |
| Large | 85,280,256 | 6,000 | 0.603227 | 65.386% | 80.893% | 0.1089% | 26.700% | 40,298 | 6.642 GiB | 976.1 MiB |

The simple mean train loss over the 250 optimizer steps ending at each selected
checkpoint was 0.590822, 0.527465, 0.519952, and 0.513665 from tiny through
large. The corresponding validation-minus-train gaps were +0.037631,
+0.030295, +0.057338, and +0.089563. The widening medium and large gaps are
consistent with excess capacity for the current approximately 50,000-trajectory
training corpus under this zero-dropout recipe.

## Decision

The 10.8M selected center is the best observed performance/memory tradeoff and
remains the default size:

- Tiny used 46.5% of the center's peak training memory and was 1.55x faster,
  but lost 1.159 percentage points of postflop action accuracy, 2.527 points of
  overall accuracy, and 12.68% on validation loss. It is a viable
  compression-oriented option, but it fails the overall-accuracy guardrail.
- Medium lost 1.093 postflop points and 0.534 overall points while using 1.79x
  the peak memory and running at 0.62x the throughput. Its conditional sizing
  error improved by 1.636 points, but it did not satisfy an advancement rule.
- Large came within 0.398 postflop points of the center, a difference smaller
  than the baseline family's 0.601-point sample standard deviation, but its
  validation loss was 8.15% worse and overall accuracy was 0.752 points worse.
  It used 4.23x the peak memory, ran at 0.26x the throughput, and worsened
  conditional sizing error by 1.971 points.

Neither larger model is on the validation-performance/compute Pareto frontier:
the 10.8M center is better on the primary metric, overall action accuracy,
validation loss, throughput, memory, and checkpoint size. None of the three new
sizes advances to seeds 2027 and 4099. Do not spend compute on the proposed
302.5M endpoint under the current corpus and recipe.

The capacity results are seed-1337 validation screens, not multi-seed or
held-out-test claims. The next controlled experiment returns to the
preregistered weight-decay comparison at the retained 10.8M size.
