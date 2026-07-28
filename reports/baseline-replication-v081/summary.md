# PokerGPT v0.8.1 baseline replication

## Scope

The unchanged 10.8M-parameter baseline was trained from scratch at seeds 2027
and 4099 after the original seed-1337 run. Every run used the v0.8.1
train/validation artifacts, complete trajectories, a 64-trajectory microbatch
with two-step accumulation, 8,000 optimizer steps, CUDA BF16, and deterministic
execution on the RTX A4000.

The seed-2027 and seed-4099 resolved configurations differ from the seed-1337
baseline only in `run_id` and `training.seed`. Current training fingerprints
cover train and validation only; their underlying file hashes match the
train/validation entries in the older seed-1337 fingerprint, which additionally
included the sealed test files.

## Training and selected checkpoints

| Seed | Selected step | Trainer validation loss | Completed step | Elapsed | Decisions/s | Peak CUDA allocation | Checkpoint SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1337 | 7,750 | 0.679179 | 8,000 | 372.7 s | 4,262.7 | 1.642 GiB | `1d5f7c7d47b9ecfdb67a85be36abef8a0f3013c96d037818083b34c0e76e17ef` |
| 2027 | 4,500 | 0.666936 | 8,000 | 390.8 s | 4,065.4 | 1.646 GiB | `25dd1af58627b190e019c79c78859040ab87e907fd1318edf75f76f67e7d4720` |
| 4099 | 6,500 | 0.651631 | 8,000 | 394.0 s | 4,032.7 | 1.648 GiB | `aa6d9a88c116b716d312382523e735d194673e2458589d693865f66a7a419e4d` |

## Replay-aware validation

All values below come from the complete 9,180-decision validation split. The
held-out test split was not accessed.

| Seed | Cross-entropy | Joint token acc. | Overall mapped action acc. | Postflop mapped action acc. | Flop | Turn | River | Illegal moves | Conditional sizing error | Conditional interval-distance MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1337 | 0.678153 | 75.436% | 77.320% | 63.332% | 67.071% | 63.588% | 55.328% | 8 / 9,180 | 24.401% | 0.0497 pot |
| 2027 | 0.665745 | 75.741% | 77.320% | 64.260% | 67.855% | 64.447% | 56.642% | 4 / 9,180 | 22.003% | 0.0342 pot |
| 4099 | 0.650443 | 76.057% | 78.148% | 64.458% | 68.781% | 64.017% | 56.204% | 3 / 9,180 | 26.087% | 0.0610 pot |
| Mean | 0.664781 | 75.744% | 77.596% | 64.017% | 67.902% | 64.017% | 56.058% | — | 24.164% | 0.0483 pot |
| Sample SD | 0.013880 | 0.310 pp | 0.478 pp | 0.601 pp | 0.856 pp | 0.430 pp | 0.669 pp | — | 2.052 pp | 0.0135 pot |

## Conclusion

The preregistered replication hypothesis is supported. Postflop action accuracy
remains weak and tightly clustered across seeds, especially on the river.
Conditional sizing remains substantially healthier than overall joint sizing:
conditional range error is 22.0%-26.1% across seeds, while overall sizing error
is 70.6%-72.2%. Natural seed variance in the primary postflop metric is about
0.60 percentage points, so the preregistered one-point advancement threshold
remains reasonable.

The next experimental stage is the baseline-size learning-rate screen. No new
held-out-test evaluation is authorized or required.

## Integrity note

The immutable final-test JSON and freeze-manifest JSON retain their recorded
SHA-256 hashes. A strict frozen-file verification on the clean `main` checkout
finds one pre-existing publication mismatch: `poker_pipeline/legality.py` is
7,910 bytes in Git but the manifest records 7,911 bytes. Appending one additional
LF byte reproduces the manifest hash exactly, so this is a trailing-blank-line
difference rather than a semantic evaluator change. The file was not modified
during these replications.
