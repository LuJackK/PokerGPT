# PokerGPT ablation and scaling program

## Goal

This program tests whether PokerGPT's postflop action weakness comes from
optimization, regularization, or model capacity while preserving the v0.8.1
data contract. These runs are supervised imitation pretraining from scratch;
they are not self-play or reinforcement learning.

All model selection and experiment design use the validation split. The frozen
seed-1337 held-out report remains immutable and must not be rerun or used as a
hyperparameter-search loop.

## Fixed controls

Unless a row explicitly changes one field, every experiment inherits
`configs/baseline_v0.8.1.json`:

- identical v0.8.1 train/validation data and trajectory-aware sampler;
- complete 320-token-or-shorter trajectories with no cropping or packing;
- effective batch of 128 trajectories (`64 x 2`);
- 8,000 optimizer steps, 400 warmup steps, and cosine decay;
- AdamW, BF16 on CUDA, deterministic execution, and seed 1337 for screening;
- validation every 250 steps and selection by minimum validation
  decision-token cross-entropy.

Scientific comparisons additionally report replay-aware validation mapped
action accuracy, postflop mapped action accuracy, legality, sizing metrics,
throughput, memory, and selected-checkpoint step. A throughput smoke is not a
scientific result.

## Execution order

### 0. Finish the baseline family

Run the unchanged baseline at seeds 2027 and 4099 before making multi-seed
claims:

```powershell
python train_poker.py configs/baseline_v0.8.1_seed2027.json
python train_poker.py configs/baseline_v0.8.1_seed4099.json
```

This establishes the natural seed variance of the current postflop behavior.

### 1. Hyperparameter screening at baseline size

Run one family at a time. The existing seed-1337 baseline is the center point.
Each command writes a complete resolved config to its new run directory.

Learning rate:

```powershell
python train_poker.py configs/baseline_v0.8.1.json --run-id hp-lr1e4-v081-seed1337 --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001
python train_poker.py configs/baseline_v0.8.1.json --run-id hp-lr6e4-v081-seed1337 --set training.peak_learning_rate=0.0006 --set training.minimum_learning_rate=0.00006
```

Dropout, after selecting the learning rate:

```powershell
python train_poker.py configs/baseline_v0.8.1.json --run-id hp-drop0-v081-seed1337 --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0
python train_poker.py configs/baseline_v0.8.1.json --run-id hp-drop20-v081-seed1337 --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.2
```

Weight decay, after selecting learning rate and dropout:

```powershell
python train_poker.py configs/baseline_v0.8.1.json --run-id hp-wd001-v081-seed1337 --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0 --set training.weight_decay=0.01
```

Do not combine winners silently: give every combined recipe its own run ID and
resolved config. Confirm a winning recipe at seeds 2027 and 4099 before making
a comparative claim.

The seed-1337 learning-rate, dropout, and weight-decay screens completed on
2026-07-28.
Peak/minimum learning rate `1e-4 / 1e-5` was selected over the `3e-4` baseline
and `6e-4`. At the selected learning rate, dropout `0` was selected over `0.1`
and `0.2`. The complete metrics and decision rationale are recorded in
`reports/hyperparameter-screen-v081/summary.md`. The selected center for the
weight-decay screen was `hp-drop0-v081-seed1337`, with weight decay `0.1`.
The `0.01` arm was 0.066 percentage points worse on postflop mapped-action
accuracy and 0.92% worse on validation loss, so it did not advance and weight
decay `0.1` remains selected.

### 2. Controlled capacity ladder

The capacity study changes only depth, width, and head count. After the
learning-rate and dropout screens completed, the capacity ladder was advanced
ahead of the weight-decay screen at the user's direction. It uses the selected
`1e-4 / 1e-5` learning rate and dropout `0`, with weight decay held at `0.1`.
The 10.8M `hp-drop0-v081-seed1337` run is therefore the paired center.

| Size | Layers | Heads | Embedding | Parameters | Relative to baseline |
|---|---:|---:|---:|---:|---:|
| Tiny | 4 | 4 | 256 | 3,256,832 | 0.30x |
| Baseline | 6 | 6 | 384 | 10,785,024 | 1.00x |
| Medium | 8 | 8 | 512 | 25,392,128 | 2.35x |
| Large | 12 | 12 | 768 | 85,280,256 | 7.91x |

The seed-1337 screen used explicit overrides because the checked-in scale
templates retain the original baseline recipe:

```powershell
python train_poker.py configs/scale_tiny_v0.8.1.json --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0
python train_poker.py configs/scale_medium_v0.8.1.json --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0
python train_poker.py configs/scale_large_v0.8.1.json --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0
```

Before the full large run, use its unchanged configured schedule with a bounded
throughput and memory smoke:

```powershell
python train_poker.py configs/scale_large_v0.8.1.json --run-id scale-large-85m-v081-selected-smoke50 --set training.peak_learning_rate=0.0001 --set training.minimum_learning_rate=0.00001 --set model.dropout=0.0 --stop-after-steps 50
```

If 64 trajectories do not fit, lower the microbatch and raise accumulation to
preserve an effective batch of 128. That creates a throughput-equivalent large
configuration and must be recorded; it does not change the scientific training
budget.

All three runs completed on 2026-07-28. The 10.8M selected center retained the
best postflop action accuracy and validation loss while using less memory and
more throughput than the 25.4M and 85.3M candidates. Tiny was substantially
cheaper but lost 1.159 postflop-action points and violated the overall-accuracy
guardrail. Neither larger model advances to more seeds, and the roughly 302.5M
endpoint remains deferred. Exact results and the tradeoff decision are in
`reports/capacity-screen-v081/summary.md`.

### 3. Postflop trajectory enrichment

The seed-4099 40%, 50%, and postflop-actor-only enrichment ladder is complete
under the selected 10.8M recipe and unchanged natural validation split. The
40% arm improved postflop mapped-action accuracy from 0.652534 to 0.658827
without harming overall accuracy, but its +0.629-point gain and 0.32%
validation-loss improvement are below the preregistered advancement
thresholds. Illegal moves increased from 8 to 23 and conditional sizing
worsened slightly.

The 50% arm reached only 0.655846 postflop accuracy while losing 5.356 preflop
points. The 70.71% postflop-actor-only extreme fell to 0.616761 postflop and
0.229184 preflop accuracy. Neither passes guardrails. Strong trajectory
filtering conditions the retained preflop policy on future postflop
participation, so no cohort advances. Exact construction, exposure, identities,
and reports are under `reports/postflop-enrichment-v1/`.

Prefer natural-population trajectory oversampling or street-aware loss
weighting for the next postflop-focused experiment.

### 4. Action-focused ablations

After baseline variance and capacity are known, prioritize:

1. action-only targets versus the current joint action/sizing token;
2. class- or street-aware action loss, with weights derived from training data
   only;
3. ordinal or distance-aware sizing auxiliary loss;
4. a hierarchical action head followed by a conditional sizing head.

These change the objective or output contract and therefore require code,
tests, a new experiment configuration, and replay-aware validation metrics
shared with the baseline. Representation changes require a new schema version
and regenerated artifacts.

## Preregistered decision rules

- Primary scientific metric: replay-aware validation postflop mapped-action
  accuracy.
- Guardrails: overall mapped-action accuracy must not fall by more than 0.5
  percentage points, illegal-move rate must not increase by more than 0.2
  percentage points, and conditional sizing quality must be reported.
- Advance a screened recipe or model size to seeds 2027 and 4099 when postflop
  action accuracy improves by at least 1.0 percentage point, or when validation
  loss improves by at least 1% without violating a guardrail.
- Treat smaller differences as inconclusive until paired multi-seed results are
  available.
- Use paired means, standard deviations, and hand- or session-grouped bootstrap
  intervals where prediction identities are available.

No new final-test evaluation is authorized by this plan. After the suite is
complete, freeze the chosen candidates and define a new held-out protocol or
label comparisons against the already-opened test split as exploratory.
