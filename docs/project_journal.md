# PokerGPT project journal

This journal records project progress, evidence, decisions, reversals, and open
questions. It is intended to be an append-only source for the final report. When
a design changes, retain the earlier decision and add a new entry explaining why
it was superseded.

## Entry template

```text
## YYYY-MM-DD - Short title

Context:
Decision:
Evidence:
Why:
Outcome:
Open questions:
Related commits/artifacts:
```

## 2026-07-11 - Repository and safe archive strategy

**Context.** The workspace initially contained the project proposal and a
20.29 GB `poker-hand-histories.zip`. The archive expands to approximately
245 GB and contains hundreds of thousands of PHH/PHHS files.

**Decision.** Initialize Git and build a streaming pipeline. Never extract the
archive. Inspect ZIP metadata and bounded member headers, then parse one selected
member at a time. Keep trial outputs under `test/artifacts/` and exclude the
archive and generated binaries from Git.

**Why.** Full extraction would require excessive disk space and make experiments
hard to reproduce or cleanly roll back. Streaming bounds memory and storage use.

**Outcome.** Git repository created on `main`. Pipeline phases were separated
into manifesting, selection, replay/parsing, tokenization, binary writing, and
validation.

**Related commit.** `b965b60`.

## 2026-07-11 - Archive reconnaissance and first corpus selection

**Evidence.** An archive-wide bounded-header scan found:

- 276,986 PHH/PHHS files: 10,088 `.phh` and 266,898 `.phhs`;
- 245,116 ACPC files, 21,782 HandHQ files, 10,000 Pluribus files, 83 WSOP
  files, and five standalone examples;
- one empty HandHQ member;
- ACPC is overwhelmingly fixed-limit and includes duplicated raw/processed
  branches;
- HandHQ mixes player counts within files and usually represents private cards
  as `????`;
- all 10,000 Pluribus hands are clean six-player `NT` no-limit Hold'em hands
  with consistent 50/100 blinds and 100 BB starting stacks.

**Decision.** Use Pluribus as the initial modeling corpus. Exclude ACPC and
HandHQ from the first training run.

**Why.** Pluribus is coherent, small enough for rapid complete validation, and
matches the no-limit six-player target. Mixing fixed-limit and incomplete-card
sources would confound the first experiment.

**Finding.** Pluribus hand numbers repeat across session folders. Train/validation
splits must therefore be grouped by session folder rather than bare hand number.
The final deterministic split contains 9,000 training hands and 1,000 validation
hands with no session overlap.

## 2026-07-11 - Stateful PHH interpretation

**Context.** PHH action codes are intentionally overloaded and cannot be mapped
to model actions by string replacement alone.

**Decision.** Replay every hand with exact `Decimal` chip arithmetic:

- `cc` becomes `CHECK` when nothing is owed and `CALL` otherwise;
- `cbr N` treats `N` as the player's street-total/raise-to amount, computes the
  incremental contribution, and becomes `BET` or `RAISE` according to state;
- `sm` and other showdown/muck operations are parsed but are not betting targets.

**Why.** Correct action labels, pot sizes, call amounts, and normalized sizing
features require the current contributions and betting state.

**Outcome.** All 10,000 Pluribus hands replayed with zero parse or observed-action
legality errors.

## 2026-07-11 - Acting-player information boundary

**Decision.** Generate data from the acting player's perspective. Include only
that player's private cards and board cards revealed so far. Exclude opponent
private cards, future board cards, future actions, names, timestamps, events, and
hand identifiers from model tokens.

**Why.** The original Pluribus files list all six private hands at the beginning.
Passing them through would leak information unavailable to a real player and
produce misleadingly strong results.

**Outcome.** Perspective masking and future-information exclusion became tested
pipeline invariants.

## 2026-07-11 - Initial decision-snapshot tokenizer

**Initial decision.** Create one independent sequence per betting decision. The
first structured representation included street labels, absolute hero seat,
five opponent placeholders with `CARD_UNKNOWN`, explicit legal-action tokens,
current-state buckets, prior-action history, and one target action.

**Why it initially seemed reasonable.** Explicit state markers made examples
easy to inspect, and legality tokens appeared likely to help a small model avoid
impossible actions.

**Validation.** The first complete Pluribus run produced 91,356 decision examples
with zero parse errors. Binary, loss-mask, index, and split-leakage checks passed.

**Limitation discovered.** The format repeated large amounts of context for every
decision and included information that was either redundant or better handled by
evaluation logic.

## 2026-07-11 - Removed legal-action hints

**Changed decision.** Remove all `LEGAL_*` tokens and do not write a legality
sidecar mask. Keep source-action legality checks only as preprocessing assertions.

**Why we changed our mind.** Supplying the legal set lets the model rely on an
external answer rather than learning poker's action grammar. It also makes raw
illegal-move rate less informative. The planned evaluation engine will identify
and penalize illegal predictions.

**Outcome.** Training data contains no legal-action hints. Raw model predictions
remain available for honest illegal-move evaluation.

**Related commit.** `23b867a`.

## 2026-07-11 - Relative players and chronological events

**Changed decision.** Make the acting player `PLAYER_1` and number other seats
clockwise. Remove repeated opponent `CARD_UNKNOWN` blocks and poker street-name
tokens. Replace the history wrapper with chronological forced-post, action, and
board-reveal events. Encode blinds as observable forced contributions.

**Why we changed our mind.** Player names and absolute seats do not generalize.
Opponent unknown-card placeholders conveyed no information. Street labels were
redundant when board reveals already define betting-round boundaries.

**Outcome.** Average decision-sequence length fell from 57.1 to 35.5 tokens and
the maximum fell from 147 to 91, while retaining causal action and board order.

**Related commit.** `759817d`.

## 2026-07-11 - Initial nanoGPT model scaffold

**Decision.** Add a small decoder-only Transformer based on nanoGPT principles:
pre-normalized blocks, causal self-attention, GELU MLPs, weight tying, masked
next-token loss, and AdamW parameter grouping.

**Why.** This matches the proposal's goal of implementing a compact generative
architecture while allowing loss to focus on poker decisions and sizing targets.

**Related commit.** `026aa72`.

## 2026-07-12 - Compositional numeric tokens

**Problem found.** The 188-token vocabulary contained 78 field-by-range numeric
tokens such as `POT_SIZE_BB_1_TO_1.5` and `AMOUNT_BB_1_TO_1.5`. The same thirteen
ranges were duplicated for six fields. Count values were duplicated similarly.

**Changed decision.** Separate fields from shared values:

```text
POT_SIZE_BB RANGE_1_TO_1.5
TO_CALL_BB RANGE_0.75_TO_1
AMOUNT_BB RANGE_2_TO_3
BOARD_COUNT COUNT_3
```

**Why we changed our mind.** Compositional tokens avoid a field-by-value vocabulary
product, make the schema easier to extend, and let range meanings share statistical
strength across contexts. The fixed vocabulary decreased from 188 to 111 tokens.

**Additional change.** Replace the single lossy effective-stack summary with
observable per-player active/all-in stack states. Folded players remain represented
by their earlier fold events and are not needlessly repeated in later state blocks.

## 2026-07-12 - Complete hero trajectories

**Problem found.** Independent decision snapshots repeatedly encoded the same hand
prefix and prevented the model from learning several decisions by the same player
as one continuous causal experience.

**Changed decision.** Use one complete trajectory for every player who makes at
least one decision in a hand. That hero remains `PLAYER_1`. A trajectory can contain
multiple `<PLAYER_1_DECISION>` points and multiple supervised targets. Public
opponent actions and board reveals remain context with zero loss.

**Why we changed our mind.** Complete trajectories preserve causal continuity,
reduce duplicated examples, and align the training unit with the model's intended
use: following one player's observable experience through a hand.

**Validation evidence.** The complete Pluribus run produced:

- 58,942 player-perspective trajectories;
- 91,356 supervised decisions;
- 53,045 training and 5,897 validation trajectories;
- mean 1.55 and maximum 8 decisions per trajectory;
- median length 44, 95th percentile 128, 99th percentile 155, maximum 218;
- zero trajectories above the 256-token block size;
- zero parse errors and zero split-group leakage.

**Batching decision.** Use `.idx` boundaries to load whole trajectories, shift
the stored loss mask with next-token targets, and right-pad batches. Never crop
into the middle of a hand or join separate hands into one attention context.

**Related commit.** `cc67075`.

## 2026-07-12 - Decision-time observations and locality review

**Current implemented status.** Complete chronological hero trajectories remain
intact. Immediately before every `<PLAYER_1_DECISION>`, the tokenizer already
repeats the current public state that cannot be reconstructed exactly from
bucketed history:

- current pot size;
- amount `PLAYER_1` must call;
- every active or all-in player's current status and stack.

Folded players are not repeated because their fold events remain earlier in the
same trajectory. Hero cards currently appear in the trajectory header, and board
cards currently appear at their causal `BOARD_REVEAL` events.

**Proposal under review, not yet implemented.** Repeat the hero's hole cards and
complete currently visible board inside every decision observation, and possibly
repeat compact blind-seat orientation. This would make the most strategically
important cards locally accessible without replacing or summarizing the betting
history. A separate street token remains unnecessary because current board count
already determines the betting phase.

**Measured context impact.** Across all 58,942 trajectories:

- current format: median 44, 99th percentile 155, maximum 218;
- repeating hole cards and current board: median 46, 99th percentile 194,
  maximum 271, with five trajectories above 256;
- also repeating blind-seat orientation: estimated median 50, 99th percentile
  216, maximum approximately 299.

**Implication.** If the local card/board and blind-seat proposal is implemented,
the context should increase from 256 to approximately 320. History must not be
truncated to preserve the old limit. Street-start snapshots, active-player count,
and last-aggressor summaries remain unnecessary because decision-time state and
the chronological trajectory already contain that information.

**Open implementation detail.** Minimum-raise state may be useful to an active
player, but it should wait until full-raise, all-in under-raise, and action-reopen
semantics are represented accurately. It is not currently encoded.

## 2026-07-13 - Decision-local cards and board implemented

**Finalized decision.** Every `<PLAYER_1_DECISION>` observation now begins with
the hero's two hole cards and the complete currently visible board:

```text
<PLAYER_1_DECISION>
PLAYER_1_HOLE_CARDS CARD_As CARD_4s
CURRENT_BOARD COUNT_3 CARD_Qs CARD_5h CARD_7s
POT_SIZE_BB RANGE_10_TO_20
TO_CALL_BB RANGE_5_TO_10
```

`CURRENT_BOARD COUNT_0` represents the preflop state without adding street-name
tokens. Chronological `BOARD_REVEAL` events remain in place because they preserve
when public information became available. Hero cards moved out of the one-time
trajectory header, avoiding a redundant copy while ensuring they are adjacent to
every supervised choice. Blind-seat orientation was not repeated; the forced-post
events and relative player order remain available in the trajectory.

**Schema impact.** Adding `CURRENT_BOARD` raises the fixed vocabulary from 111 to
112 tokens and advances the artifact format to
`complete_player_perspective_trajectories_v2`. The default context increases from
256 to 320 rather than truncating any early history.

**Full Pluribus validation.** A fresh streaming run over all 10,000 selected hands
produced the same 58,942 trajectories and 91,356 supervised decisions, with zero
parse errors and zero train/validation split-group overlap. Updated trajectory
lengths are median 46, 95th percentile 161, 99th percentile 194, and maximum 271.
Five trajectories would exceed the former 256-token context; none exceeds 320.
The artifact validator additionally checks that every decision observation has
two local hero cards and a correctly framed zero-, three-, four-, or five-card
current board.

## 2026-07-14 - Deep-stack range resolution

**Problem found.** The original shared range vocabulary ended at
`RANGE_GT_50`. A full Pluribus audit found that 309,375 of 309,930 active-stack
observations (99.82%) collapsed into that one bucket, making 55 BB, 100 BB, and
200 BB indistinguishable.

**Changed decision.** Replace `RANGE_GT_50` with four compositional ranges:

- `RANGE_50_TO_75`;
- `RANGE_75_TO_100`;
- `RANGE_100_TO_150`;
- `RANGE_GT_150`.

The boundaries remain shared by stacks, pots, calls, and action-sizing fields.
The fixed vocabulary increases from 112 to 115 tokens, the pipeline version
advances to 0.6.0, and existing binary artifacts must be regenerated with their
matching `meta.pkl`. Sequence lengths and the 320-token context limit do not
change.

**Post-change audit.** Across the same 309,930 active-stack observations, 307,291
(99.15%) fall in `RANGE_75_TO_100`, 2,084 (0.67%) fall in
`RANGE_50_TO_75`, and 555 (0.18%) are at or below 50 BB. The Pluribus corpus
starts every hand at 100 BB, so a large high-stack mode is expected; the change
improves strategically meaningful resolution rather than attempting to balance
the observed distribution artificially. The 100-to-150 and above-150 ranges are
available for future deeper-stack corpora.

## Current open questions

- Finalize training hyperparameters and compute budget for the first baseline.
- Build the evaluation engine for action accuracy, top-k accuracy, illegal-move
  rate, street-specific confusion, and sizing-bucket error.
- Decide whether raw illegal moves receive only a reported metric or an explicit
  evaluation penalty score.
- Compare action-only loss against joint action-and-sizing loss.
- Determine whether HandHQ hands with known hero cards add useful diversity after
  the Pluribus baseline.
- Monitor the revised amount buckets with validation accuracy and sizing error.
- Measure whether explicit per-player stacks improve validation accuracy relative
  to a smaller summary-state representation.

## 2026-07-15 - One supervised token per hero decision

**Accepted decision.** Compress every hero decision into exactly one target:

- fold becomes `ACTION_FOLD`;
- check or call becomes `ACTION_PASSIVE`;
- a non-all-in bet or raise becomes one pot-relative nonzero `RANGE_*` token;
- an aggressive contribution that consumes the remaining stack becomes
  `ACTION_ALL_IN`.

`RANGE_ZERO` remains available for zero-valued public state fields but is invalid
as a hero decision. Opponent actions remain explicit action-plus-amount context,
so the compression changes only supervised hero targets. The poker engine recovers
check versus call from `to_call` and bet versus raise from `current_bet`.

**Why.** Every decision now has equal loss weight, action and sizing cannot
contradict one another, and inference ends after one forward pass and one selected
token. The Transformer and masked next-token cross-entropy do not change.

**Implementation.** Pipeline version 0.7.0 uses format
`complete_player_perspective_single_decision_token_v3` and a 117-token vocabulary.
The tokenizer emits one masked token per decision; the validator requires exactly
one valid decision target in each decision span. `meta.pkl` records the fixed
decision-token set and an executable representative for every nonzero range. Each
observed bucket uses its exact training-split median ratio; empty buckets use a
documented deterministic in-bucket fallback. Inference renormalizes only decision
logits, supports grouped greedy decoding, direct one-token sampling, and raw engine
interpretation. Evaluation helpers aggregate three-way action probabilities,
recover five-way actions, and track sizing, street, confusion, and pre-clamp
legality metrics.

**Validation status.** Fixture preprocessing, binary alignment, all-in detection,
metadata, and artifact validation tests pass. Full Pluribus artifacts remain stale
until regenerated and validated with version 0.7.0; retain `block_size = 320` until
that run reports the new maximum complete-trajectory length.

## 2026-07-15 - Version 0.7.0 full Pluribus regeneration

The production pipeline regenerated all 10,000 selected Pluribus NT six-max hands
under `data/processed/` without extracting the archive. Deterministic session-group
splitting assigned 9,000 source hands to training and 1,000 to validation, with 83
training groups, nine validation groups, and zero overlap.

**Validated output.** The run produced:

- 58,942 complete hero trajectories: 53,045 train and 5,897 validation;
- 91,356 supervised decisions and exactly 91,356 supervised tokens;
- 48,271 folds, 24,613 passive decisions, 18,128 non-all-in range decisions,
  and 344 aggressive all-ins;
- zero parse errors and zero trajectories over `block_size = 320`;
- trajectory length median 46, 95th percentile 157, 99th percentile 190, and
  maximum 271.

Artifact validation passed framing, vocabulary bounds, one-target-per-decision,
decision-token validity, complete-trajectory length, binary alignment, and split
isolation checks with no errors. Because the maximum remains 271, keep
`block_size = 320` for the first baseline.

## 2026-07-15 - First-baseline readiness checkpoint

Version 0.7.0 is now the baseline data contract: its 117-token vocabulary,
matching `meta.pkl`, and regenerated Pluribus binaries validated with no errors.
Decision-only decoding and initial action, sizing, street, confusion, and raw
legality metrics are implemented. The seven available pipeline tests pass; seven
PyTorch-dependent tests were skipped in the current environment. The next blocker
is the reproducible trainer and fully resumable checkpointing, followed by the
one-batch overfit and short smoke runs.

## 2026-07-20 - Full HandHQ eligibility and selection-bias audit

**Context.** HandHQ was the main candidate for adding varied stacks and table
sizes to the Pluribus baseline, but bounded first-hand samples had found no hand
combining finite stacks with known hero cards. A sample could not rule out a rare
usable intersection elsewhere in the archive.

**Method.** Added `audit_handhq.py` and a streaming audit module. The audit read
and released one ZIP member at a time, retained no hand histories or player
identifiers, and wrote compact aggregate JSON and Markdown reports. It inspected
all 21,782 HandHQ members and all 21,606,087 contained NT hands. A candidate
required finite nonnegative starting stacks for every seat and two known cards
for at least one acting player; candidates would then have been required to pass
the existing complete exact-`Decimal` replay. Known-card selection was measured
against unknown-card actors within the same known-card hands to control for
hand- and site-level differences.

**Evidence.** The complete four-way census found:

- 15,609,342 finite-stack hands with no known-card actor;
- 813,467 nonfinite-stack hands with at least one known-card actor;
- 5,183,278 nonfinite-stack hands with no known-card actor;
- zero finite-stack hands with a known-card actor.

Thus HandHQ contributes zero candidate hands, zero replay-valid trajectories,
and zero supervised decisions under the current representation. The audit had
one known zero-byte member, zero parse errors among nonempty members, and no
malformed NT hands.

The known-card subset is also severely selected. In known-card hands, 1,177,710
known-card acting perspectives folded 0.27%, acted postflop 99.83%, and had a
showdown/muck marker 57.12% of the time. The 3,152,499 unknown-card acting
perspectives in those same hands folded 84.73%, acted postflop 20.71%, and had a
showdown/muck marker 15.23% of the time.

**Decision.** Exclude HandHQ from current supervised training, not merely from
the first baseline. Reconsider it only if another source supplies finite stacks
or a future reconstruction method is causally valid and explicitly addresses
the demonstrated known-card selection bias.

**Outcome.** The central HandHQ uncertainty is resolved. Pluribus remains the
six-max anchor; HandHQ cannot supply the proposed varied-stack expansion under
the current data contract.

**Related artifacts.** `audit_handhq.py`, `poker_pipeline/handhq_audit.py`,
`data/processed/handhq_audit.json`, and `data/processed/handhq_audit.md`.

## 2026-07-21 - First-baseline schema locked to Pluribus fixed format

**Source-contract audit.** A streaming pass over all 10,000 selected Pluribus
members confirmed one exact format: every hand is six-player NT, every seat
starts at 100 BB, every ante is zero, and normalized blinds are
`(0.5, 1, 0, 0, 0, 0)`. The source's literal 50/100 chip values are not part of
the model contract because all chip amounts are normalized by the big blind.
The resulting baseline is six-max 100-BB play with arbitrary chip denomination.

**Token redundancy audit.** The validated v0.7.0 binaries contain 58,942
trajectories, 3,736,674 total tokens, and 91,356 supervised tokens.
`TABLE_SIZE` and `COUNT_6` each occur exactly 58,942 times. `POST_BLIND` occurs
117,884 times, while `VALUE_BB_0.5` and `VALUE_BB_1` each occur 58,942 times.
`POST_ANTE`, `POST_STRADDLE`, `COUNT_2`, `COUNT_7` through `COUNT_10`, and
`PLAYER_7` through `PLAYER_10` have zero corpus frequency. `<PAD>` also has zero
stored frequency by design because padding is added only during batching.

**Accepted position encoding.** Remove `TABLE_SIZE COUNT_6` and both encoded
blind posts. Begin every trajectory with exactly one of
`POSITION_SMALL_BLIND`, `POSITION_BIG_BLIND`, `POSITION_UTG`,
`POSITION_HIJACK`, `POSITION_CUTOFF`, or `POSITION_BUTTON`. Relative player
numbers remain clockwise from the hero, so the single position token anchors all
six seats. Replay still applies the forced posts internally to compute exact
pot, call, contribution, and remaining-stack state; only their redundant token
emission is removed. The encoder rejects trajectories outside the audited
six-max, 100-BB, ante-free, unstraddled 0.5/1-BB contract.

This replaces eight constant tokens with one token per trajectory, saving
exactly seven tokens each and 412,594 tokens corpus-wide. The implied v0.8.0
lengths are minimum 31, median 39, 95th percentile 150, 99th percentile 183,
and maximum 264. Retain `block_size = 320` rather than retuning context for this
small fixed-prefix reduction.

**Sizing-output audit.** All nonzero range buckets remain in the vocabulary
because deep ranges carry substantial context information. For example,
`RANGE_20_TO_50`, `RANGE_50_TO_75`, `RANGE_75_TO_100`,
`RANGE_100_TO_150`, and `RANGE_GT_150` occur in context 6,002, 3,253,
307,888, 371, and 33 times respectively, but have zero supervised occurrences.
The valid sizing outputs are therefore fixed to the corpus-observed ranges from
`RANGE_0_TO_0.25` through `RANGE_10_TO_20`; the final two have one supervised
training example each. Deeper buckets are context-only and are excluded from
decision-logit renormalization and executable representatives. `ACTION_ALL_IN`
continues to represent aggressive actions that consume the remaining stack.

**Schema impact.** Pipeline version 0.8.0 uses format
`pluribus_6max_100bb_position_single_decision_v4` and a 107-token vocabulary.
The vocabulary retains only board counts 0, 1, 3, 4, and 5 and players 1-6.
Metadata now records the fixed game contract, position-token set, full context
range set, and narrower sizing-output set. Validation requires the exact current
version, format, vocabulary mappings, game contract, decision outputs,
representatives, and one position prefix per trajectory. `stats.json` now records
total, context, and supervised frequency for every vocabulary token; artifact
validation recomputes those counts from the binaries and requires an exact match.

**Validation status.** Fixture preprocessing, all six position mappings,
vocabulary pruning, fixed-contract rejection, metadata, binary alignment, and
artifact validation tests pass. The production binaries below `data/processed/`
remain validated v0.7.0 artifacts and are intentionally stale until the next
step regenerates the full Pluribus corpus under v0.8.0. Do not begin training
with those stale binaries.

## 2026-07-21 - Replace coarse BB stacks with per-player stack-to-pot state

**Problem found before regeneration.** The fixed 100-BB corpus makes the existing
`STACK_BB` observation nearly constant: 99.15% of hero decisions are in
`RANGE_75_TO_100`, 90% retain at least 95.25 BB, only 780 of 91,356 decisions
occur at 75 BB or less, and only 40 occur at 50 BB or less. The bucket therefore
aliases materially different stacks such as 76 BB and 99.5 BB. Removing stacks
entirely is still unsafe because bucketed action history cannot reconstruct exact
remaining all-in capacity or side-pot exposure.

**Accepted replacement.** Replace each active player's
`STACK_BB RANGE_*` pair with `STACK_POT RANGE_*`, calculated using exact remaining
chips divided by the exact public pot before the decision and then assigned to
the shared range vocabulary. Keep `STATUS_ALL_IN` as the exact zero-stack state
and omit its redundant `STACK_POT RANGE_ZERO` pair. This is a player-specific
stack-to-pot feature; it should not be confused with a single table-wide
effective-SPR summary.

The full streaming trial produced 309,561 active-player `STACK_POT` observations:
46.87% fall in `RANGE_50_TO_75`, 28.27% in `RANGE_20_TO_50`, 13.02% in
`RANGE_10_TO_20`, 7.51% in `RANGE_5_TO_10`, and 4.33% below 5. The feature is
substantially better distributed while retaining every nonfolded player's
approximate all-in capacity relative to the current pot.

**Additional redundancy removals.** Omit `CURRENT_BOARD COUNT_0` preflop because
the absence of a preceding board reveal already establishes an empty board. Keep
`CURRENT_BOARD COUNT_3/4/5` and all visible cards after a reveal. Also remove the
`<PLAYER_STATES>` delimiter: the state records begin deterministically after the
fixed `TO_CALL_BB RANGE_*` pair. Validation now tracks causal `BOARD_REVEAL`
events and requires every postflop local board copy to match the complete visible
board exactly, while requiring the preflop observation to proceed directly to
`POT_SIZE_BB`.

**Final v0.8.0 contract.** This revision supersedes the earlier unreleased v4
schema entry above. Version 0.8.0 now uses format
`pluribus_6max_100bb_spr_position_single_decision_v5` and a 105-token vocabulary.
A full streaming trial below `test/artifacts/schema-v08-spr-audit/` processed all
10,000 Pluribus hands into 58,942 trajectories and 91,356 supervised decisions
with zero parse errors. It contains 3,108,586 tokens, 628,088 fewer than v0.7.0.
Measured trajectory lengths are minimum 28, median 36, 95th percentile 144,
99th percentile 175, and maximum 255; all remain below `block_size = 320`.

Artifact validation passed vocabulary and metadata identity, causal board
framing, position prefixes, one target per decision, token-frequency agreement,
binary alignment, context limits, and split isolation. Production artifacts in
`data/processed/` remain intentionally untouched v0.7.0 outputs until the next
production regeneration step.

## 2026-07-22 - Production v0.8.0 regeneration and portable training bundle

**Production regeneration.** Streamed the 10,000 selected Pluribus members from
`poker-hand-histories.zip` directly into `data/processed/` under the finalized
v0.8.0 schema. The source archive was never extracted. The run reproduced the
full-trial counts: 58,942 trajectories, 91,356 supervised decisions, 3,108,586
tokens, zero parse errors, and no trajectory above `block_size = 320`.

Validation passed schema and vocabulary identity, decision targets, causal board
framing, position prefixes, token-frequency agreement, binary alignment, context
lengths, and train/validation group isolation. Training contains 53,045
trajectories and 82,319 targets; validation contains 5,897 trajectories and 9,037
targets. The production maximum trajectory is 255 tokens.

**Portable bundle.** Packaged the files required for training and artifact audit
as `artifacts/pokergpt-pluribus-v0.8.0.zip`. The bundle is 997,386 bytes and has
SHA-256
`E2C1B3B75AB02623EB06A93167D221105BEA259889294A9351D48D457CA1DDD6`.
It includes train/validation token binaries, aligned loss masks, trajectory
indexes, `meta.pkl`, statistics, preprocessing and validation manifests, parse
errors, and audit samples. A training machine can extract this bundle into
`data/processed/` and does not need the 20 GB raw archive.

The repository globally ignores generated `.bin` and `.pkl` files, so the single
versioned ZIP is the intended portable repository payload. Keep it private unless
the source dataset's redistribution terms have been confirmed for public release.

**Manifest integrity correction.** The first bundle draft exposed that the
preprocessing manifest enumerated unrelated pre-existing files in its output
directory, including HandHQ reports and the prior validation report. Restricted
the manifest to the ten files actually produced by preprocessing and extended
artifact validation to recompute and require every declared byte length and
SHA-256. Regenerated and revalidated production artifacts, then rebuilt the
portable bundle. The corrected bundle is 997,224 bytes with SHA-256
`72C6EFE9D8AA69B26F2FD0640874E30A757CF9ACE05334A6E28E26D16822A00B`;
the earlier draft checksum in this entry is superseded and must not be used.

## 2026-07-22 - Reproducible trainer implementation plan

**Plan.** Added `docs/training_plan.md` as the implementation contract for the
first supervised baseline. It defines initialization and dataset-identity
checks, deterministic length-aware batching, mixed precision, decision-weighted
gradient accumulation, validation, atomic fully resumable checkpoints, logging,
and staged verification through unit, one-batch overfit, CPU smoke, and CUDA
smoke tests.

**Provisional first-run settings.** Start with 64 trajectories per microbatch,
two-step gradient accumulation, AdamW at a peak learning rate of `3e-4`, 400
warmup steps, cosine decay to `3e-5`, global gradient clipping at 1.0, and 8,000
optimizer steps. Prefer BF16 and fall back to scaled FP16. These trainer settings
remain hypotheses until the smoke runs; the v0.8.0 data and model representation
contract remains unchanged.

**Experiment policy.** Manual hyperparameter changes create new immutable runs.
Training hyperparameter tuning is kept separate from scientific ablations.
Ablation claims will change one component at a time, preserve the split and
training budget, and use paired multi-seed comparisons on shared downstream
metrics.

**Held-out test addition.** Before the full baseline, revise the derived split to
target approximately 85% train, 10% validation, and 5% final test by source hand,
while keeping Pluribus session folders indivisible. Produce a new versioned
artifact revision rather than overwriting v0.8.0. Training-derived range
representatives remain train-only; validation selects checkpoints and
hyperparameters; the test set remains untouched until the candidate and
evaluation procedure are frozen.

## 2026-07-22 - Trainer implementation begins with batching and checkpoints

**Deterministic batching foundation.** Extended `PokerTrajectoryDataset` to
expose the complete shifted length of every trajectory and added a resumable
length-aware batch sampler. Each epoch uses the permutation seed `seed + epoch`,
sorts only inside bounded pools, shuffles the resulting batches, and records the
next batch cursor. The sampler rejects incompatible saved state and retains the
no-cropping, no-concatenation trajectory contract.

**Checkpoint foundation.** Added streaming SHA-256 identity over `meta.pkl` and
the token, mask, and index files for train, validation, and test; Python and
PyTorch CPU/CUDA RNG capture and restoration; atomic same-directory checkpoint
replacement; a versioned required-key contract; and exact dataset, training,
and model configuration compatibility checks. Generated run directories are
now ignored by Git.

**Verification status.** Added focused sampler and checkpoint tests. Static
compilation succeeds and all data-pipeline tests pass in the local bundled
runtime. That runtime does not include PyTorch, so the model, sampler, and
checkpoint tests are present but remain skipped here; they must be executed in
the PyTorch training environment before this implementation slice is accepted.

## 2026-07-22 - Core trainer and smoke-run path implemented

**Training loop.** Added the configuration-driven trainer and CLI. The trainer
validates the preprocessing contract, fingerprints all three data splits,
constructs the held-out test dataset without evaluating it, trains on complete
trajectories with deterministic length-aware batches, and normalizes accumulated
gradients by the total number of supervised decisions before clipping. It uses
AdamW, linear warmup followed by cosine decay, BF16 or scaled FP16 on CUDA, and
FP32 on CPU.

**Metrics and run records.** Training and validation JSONL records now include
decision-weighted cross-entropy, exact decision-token accuracy, grouped action
and top-k accuracy, per-group accuracy and confusion, sizing accuracy, sizing
ratio error, class counts, gradient norm, learning rate, throughput, elapsed
time, and peak CUDA memory. Fresh runs write an immutable resolved
configuration, environment report, dataset fingerprint, and atomic best/latest
checkpoints. Resume restores model, optimizer, scheduler, scaler, sampler
cursor, counters, elapsed time, and Python/PyTorch CPU/CUDA RNG state, and
rejects configuration or dataset mismatches.

**Configurations and verification gates.** Added the locked full baseline
configuration and a separate 20-step small-model CPU smoke configuration for
the forthcoming v0.8.1 three-way artifacts. Added tests for decision-weighted
gradient equivalence, validation weighting, four-step uninterrupted versus
checkpoint/resume identity, and one-batch overfitting. Static compilation and
all non-PyTorch tests pass locally. PyTorch execution remains an outstanding
gate because this desktop runtime has no PyTorch installation; the v0.8.1
three-way artifacts are also still required before the real-data smoke runs.

**PyTorch artifact-reader compatibility.** The binary files remain little-endian
`uint16`, but the loader maps their storage through PyTorch's broadly supported
signed `int16` dtype and then converts slices to `long`. The trainer rejects a
vocabulary above 32,768, so every valid token has the same bit pattern and value
under either 16-bit interpretation; this avoids relying on limited eager-mode
support for unsigned 16-bit tensors.

## 2026-07-23 - Three-way artifacts and first RTX baseline complete

**Training environment and verification gates.** Created the workspace-local
`.venv` with PyTorch 2.6.0 CUDA 12.4 support and confirmed CUDA BF16 on the
NVIDIA RTX A4000. All 31 tests pass. The fixed one-batch test reached loss
0.000055 and exact decision accuracy 1.0. The 20-step small-model CPU smoke
completed across an intentional checkpoint resume, with validation loss falling
from 3.991997 at step 5 to 3.411342 at step 20.

The 50-step production-model CUDA smoke used BF16, 64 trajectories per
microbatch, and two-step gradient accumulation. It completed an intentional
resume at step 25 and reduced validation loss from 2.980685 to 1.667070. The
resume gate exposed that loading a checkpoint directly onto CUDA also moved the
saved CPU RNG tensor to CUDA; checkpoint loading now stages on CPU and RNG
restoration explicitly normalizes CPU and CUDA state tensors. A CUDA-mapped RNG
regression test covers the correction.

**Version 0.8.1 three-way release.** Deterministically split all 10,000 selected
Pluribus NT six-max source hands by indivisible session folder into 8,500 train,
1,000 validation, and 500 held-out test hands. The resulting 81/7/4 session
groups have zero pairwise overlap. Streamed the source ZIP without extracting
it and regenerated 50,112 train, 5,884 validation, and 2,946 test trajectories.
The splits contain 77,762, 9,180, and 4,414 supervised decisions respectively,
for unchanged totals of 58,942 trajectories, 3,108,586 tokens, and 91,356
decisions. Validation passed with zero parse errors and maximum trajectory
length 255.

Packaged the 15 required training and audit files as
`artifacts/pokergpt-pluribus-v0.8.1.zip`. The bundle is 938,936 bytes with
SHA-256
`07588049AD6F1F89AC34AFF424B10DC72BB93BAF2BD53854C76E4BE9EAA31BD4`.
The two-way v0.8.0 bundle remains available only as a legacy release.

**First full baseline.** Completed `baseline-v081-seed1337` for 8,000 optimizer
steps with the locked approximately 10.8-million-parameter model, CUDA BF16,
64-by-2 batching, and validation-only checkpoint selection. Training processed
1,024,000 trajectory presentations, 53,053,177 tokens, and 1,588,768 supervised
decisions in 372.9 seconds of recorded trainer time. Peak PyTorch CUDA allocation
was 1,762,866,688 bytes.

Validation selected `best.pt` at step 7,750 with loss 0.679179. The completed
step-8,000 state had validation loss 0.699043, exact decision-token accuracy
0.751089, grouped action accuracy 0.768301, action top-k accuracy 0.973747,
aggressive sizing accuracy 0.291209, and representative-ratio MAE 0.083294.
`latest.pt` records step 8,000 and both checkpoints contain the complete resume
contract. The held-out test split has not been evaluated; it remains reserved
until the legality/street-aware evaluation procedure and candidate checkpoint
identity are frozen.

## 2026-07-23 - Exact legality foundation and baseline identity record

Implemented an exact no-limit betting-legality snapshot for evaluator use. It
maps passive predictions to check or call from exact state, distinguishes bet
from raise, permits folds only when facing a wager, enforces minimum bets and
full-raise increments, permits undersized aggression only when it is an all-in,
and tracks whether a short all-in reopens action for each player. RANGE token
bounds and executable representatives use exact `Decimal` pot-to-chip
conversion. The evaluator accumulator now reports a combined raw illegal-move
rate alongside action-only and aggressive-size-only diagnostics.

Added synthetic cases for check/call mapping, bet versus raise, fold
availability, aggressive all-ins, minimum raises, short all-in under-raises,
action reopening, and range-bound inclusivity. The full suite now contains 42
passing tests. No held-out test examples were scored or decoded during this
work.

Added write-once candidate identity records and canonical configuration
hashing. The synced step-7,750 `best.pt` record confirms seed 1337, validation
loss 0.6791787324647758, dataset fingerprint
`521316d3f395e4ef078cbb8c1eb3214b898ea5721183ff7b301ef088f0ff0109`,
configuration hash
`676d83bbed9790a8e7da0f3a5ef2b7c27f0fa4dba6fb48fc19b8b46da80616f2`,
bundle hash
`07588049ad6f1f89ac34aff424b10dc72bb93baf2bd53854c76e4be9eaa31bd4`,
and checkpoint hash
`1d5f7c7d47b9ecfdb67a85be36abef8a0f3013c96d037818083b34c0e76e17ef`.
The original training environment recorded Python 3.12.13, PyTorch 2.6.0
CUDA 12.4, BF16, and NVIDIA RTX A4000, but did not capture a Git commit or dirty
state. That provenance gap is preserved explicitly and must not be
retroactively filled with an assumed commit. Future runs capture the canonical
configuration hash and expanded CPU/GPU runtime details at initialization.

## 2026-07-23 - Evaluator frozen and held-out test scored once

Completed `pokergpt-replay-evaluator-v1`. Normal dataset construction now
refuses the test split and training opens only train and validation. Evaluation
streams exact selected PHH members, checks ZIP CRC and sizes, re-tokenizes each
trajectory, and requires byte-exact alignment with the prepared binary before
using its replay state. The 45-test suite covers the split gate, one-time
receipt, four-street end-to-end replay, freeze verification, and tamper
rejection in addition to the detailed legality cases.

The complete 9,180-decision validation pass produced joint token accuracy
0.754357, mapped action accuracy 0.773203, mapped action top-2 accuracy 0.974401,
and illegal-move rate 0.000871. All eight validation illegal predictions were
folds when no wager was faced. Frozen evaluator manifest SHA-256 is
`aacdbdb1afb9afc570fe96bae1bf2f3bddae99256db6ae8a7c68f90f2b7c3684`.

After the freeze manifest and all frozen source hashes verified, consumed the
one-time test access receipt and evaluated step-7,750 `best.pt` on all 4,414
held-out decisions. Joint token accuracy is 0.767331, token top-3 is 0.968962,
mapped five-way action accuracy is 0.784323, mapped action top-2 is 0.974626,
and illegal-move rate is 0.000906 (four moves). Overall sizing-range error is
0.686343; conditional on choosing the correct aggressive action it is 0.216763,
with range-interval distance MAE 0.029187 pot. The final JSON report SHA-256 is
`8833fd3edffe69501242baadbb13044d85d61ed9c9fccdf6a162ca5a184200b0`.

The main held-out weakness is action selection after the flop, especially
folding instead of calling and checking instead of betting. Conditional sizing
is substantially healthier, so the hierarchical size head is not the next
intervention. The next run is the unchanged seed-2027 baseline replication,
followed by seed 4099 before multi-seed claims. Keep 64-by-2 batching for strict
comparability; benchmark 128-by-1 separately as a throughput-only candidate.

## 2026-07-23 - Long-running validation shadow trajectories

Added a separate replay-backed diagnostic for observing the frozen candidate
over realistic long sequences without modifying the evaluator or reopening the
held-out test split. `analyze_long_trajectories.py` streams the selected
validation hands, proves byte-exact trajectory alignment, predicts every hero
decision, and reports complete-trajectory accuracy, decision-depth survival,
length bands, calibration, action mix, legality, session-order stability, and
readable traces for the longest hands. Recorded actions advance the exact replay
state, so this is teacher-forced shadow play rather than counterfactual
self-play; the model is not supervised to generate boards, pots, or opponent
actions.

The run covered all 1,000 validation source hands, 5,884 player-perspective
trajectories, and 9,180 decisions. Its full frozen-metric dictionary exactly
matched the immutable validation report. Overall token/action accuracy remained
0.754357/0.773203, but the 687 trajectories with at least four hero decisions
fell to 0.571705/0.588501, and only 7.13% were fully token-correct. Predicted
bet-or-raise frequency versus recorded frequency was 6.42%/23.52% on the flop,
0.32%/24.38% on the turn, and 2.04%/30.80% on the river. The qualitative traces
show repeated correct checks followed by folds where the recorded player called
or raised. This strengthens the existing action-selection diagnosis while
preserving conditional sizing as the healthier component. The report is under
`reports/long-trajectory-shadow-v1/`; the evaluator freeze manifest still
verifies, and no test access occurred.

## 2026-07-24 - Novel synthetic trajectory probe

Clarified that the validation shadow session used real unseen hands rather than
a newly generated trajectory. Added `evaluate_novel_trajectory.py` and authored
one fixed, legal six-max 100-BB PHH scenario before inspecting its predictions.
The hijack hero holds As Qs, opens and calls a three-bet in a three-way pot, then
takes an eight-decision check/call line across a Qh-7d-2c-Tc-3s board. Exact
replay produced a complete 252-token trajectory, opponent private cards were
absent from model input, and an exhaustive comparison found no identical
encoding among all 50,112 training trajectories. Seven of eight complete
decision prefixes were also absent; the opening prefix had three exact training
matches. The test split remained sealed.

The frozen seed-1337 model matched three of eight authored tokens/actions, with
all eight raw outputs legal. It reproduced the 2.25-BB opening bucket as 2.24
BB, preferred a further raise instead of calling the three-bet, preferred a
roughly half-pot flop bet instead of checking, then folded in the separate
teacher-forced state facing the flop bet. It matched the turn check and call
with high confidence. On the river it preferred a 61-BB all-in over checking
and, in the alternate authored branch facing a 43-BB bet, narrowly preferred
folding. These per-state predictions are teacher-forced alternatives, not one
self-consistent counterfactual branch; continuing a generated branch requires
an engine and reactive opponent policy. The fixture is below `test/artifacts/`
and the JSON/Markdown report is under
`reports/novel-synthetic-trajectory-v1/`.

## 2026-07-24 - Interactive six-seat play harness product plan

Defined the complete target for the first counterfactual play layer in
`docs/play_harness_plan.md`. The product is a local six-seat browser table where
zero through six seats can be human-controlled and PokerGPT fills the remainder.
Human actions use the same interface, bot turns run automatically, and the UI
displays model predictions, sampled sizes, legality, repairs, and executed public
actions.

Controllers attach to physical seats while the button and six position roles
rotate between hands. Each hand starts with six fresh 100-BB stacks, 0.5/1-BB
blinds, no ante, and no straddle. Ending stacks are shown but never carried into
the next hand.

The engine is authoritative. Every PokerGPT seat maintains a separate private
v0.8.1 trajectory with that seat rotated to `PLAYER_1`; opponent hole cards are
never included. Inference appends the current observation to a temporary prefix.
After legality checking and execution, the acting bot commits the token for the
action that actually occurred, not an illegal raw prediction that was repaired.
Raw predictions remain separately recorded for honest legality telemetry.

Interactive sizing intentionally differs from the evaluator's deterministic
training-derived representative. When the model selects a `RANGE_*` token, play
samples a reproducible uniform integer chip contribution from the exact
open-lower/closed-upper pot-relative interval. The raw sample is checked without
masking the model. If needed, execution first samples from the intersection of
the predicted interval and legal size range, then uses a visible deterministic
repair only when no legal amount exists inside the interval.

The default model decision rule matches the frozen evaluator's argmax over the
fixed decision tokens. Random range sizing is a separate operation and does not
imply sampled action-token selection. The first vertical slice is one human
against five PokerGPT seats on a seeded complete hand, followed by stack reset
and button rotation.

## 2026-07-24 - Play harness authoritative backend foundation

Implemented the backend-first engine slice under `poker_play/` without adding UI
or modifying the frozen evaluator. PokerKit 0.7.4 is pinned behind a narrow
six-max adapter. Physical seats remain stable while per-hand PokerKit indexes
map to small blind, big blind, UTG, hijack, cutoff, and button. The adapter owns
seeded dealing, legal action and size bounds, integer-chip execution, board
progression, showdown or fold settlement, canonical events, and public state
snapshots.

Added a serialized multi-hand session boundary with stale-command rejection.
Completed hands rotate the button unless configured as fixed, derive a fresh
deterministic deal seed, and create a new engine with six independent 100-BB
starting stacks. The opening snapshot already includes automatic blind posts,
so each seat's visible stack plus current bet equals 10,000 chips.

Ten focused tests cover position mapping, preflop and postflop order,
deterministic cards, legality mirroring, invalid and out-of-turn rejection,
all-in telemetry, complete showdown settlement, chip conservation, stale
commands, reset, and rotation. An additional 200 seeded scripted hands completed
with exact 60,000-chip conservation and zero residual pot.

## 2026-07-25 - Local play-harness API and table UI

Implemented the local browser surface and its FastAPI boundary. The setup view
supports zero through six human seats, explicit per-seat controller overrides,
session seed, opening button, and fixed or rotating button configuration. The
table renders all six physical seats, positions and blind markers, current
actor, stacks, bets, board, pot, public action feed, human controls, bot
telemetry, awards, transcript download, and the independent next-hand reset.

The API remains the privacy and rules boundary. Human actions are revalidated by
the authoritative engine and carry the expected event sequence. Pass-and-play
requires explicit handoff confirmation before revealing only the current human
actor's cards; all other private cards remain hidden. Public transcripts omit
private deal events and expose cards only for non-folded seats at a completed
showdown. Preserved dealt cards were added to the engine adapter because
PokerKit may clear its internal hole-card collections during automated
showdown settlement.

Live trajectory construction and checkpoint inference are still intentionally
pending. Until that backend slice exists, automatic seats use a deterministic
check/call policy and every API/UI telemetry record labels it
`TEMPORARY_PASSIVE_POLICY` with `PENDING_LIVE_INFERENCE`; the interface never
presents those actions as PokerGPT predictions. Fifteen focused engine,
position, API, privacy, bot-only completion, transcript, and hand-reset tests
pass.

## 2026-07-25 - Play harness changed to a native single-process application

Replaced the FastAPI, WebSocket, browser, and static-asset implementation with a
native Tkinter desktop interface after clarifying that the harness must be a
lightweight locally runnable program rather than a local web service. The
launcher now creates one operating-system window in one Python process and
requires no port, browser, network connection, or UI framework dependency.
`requirements-play.txt` is back to PokerKit alone because Tkinter ships with the
Windows Python installation.

Extracted the controller, privacy, automatic-turn, snapshot, and transcript
behavior into a framework-free `PlayHarness`. The desktop surface retains setup,
explicit seat assignment, pass-and-play card reveals, six-seat table rendering,
legal human controls and exact sizing bounds, public action feed, temporary bot
telemetry, showdown results, transcript export, stack reset, and button
rotation. The superseded web API, static HTML/CSS/JavaScript, and FastAPI tests
were removed rather than kept as an unused alternate architecture.

## 2026-07-25 - Pretrained-model play integration plan

Added `docs/play_harness_model_integration_plan.md` as the implementation-ready
path from the temporary passive controller to the immutable v0.8.1 seed-1337
checkpoint. The plan separates artifact-checked model loading, exact private
live trajectories, reproducible integer range sizing, legality repair,
model-backed controllers, responsive desktop integration, and deterministic
transcripts into independently gated phases.

The local checkpoint and v0.8.1 bundle match the frozen candidate hashes. The
loose `data/processed/meta.pkl` is still the legacy v0.8.0 metadata, so live
inference must stream the small matching `meta.pkl` member directly from the
v0.8.1 bundle rather than relying on that directory. The plan also treats every
file in the evaluator freeze manifest as immutable, uses only train/validation
hands for offline/live token-equivalence proofs, and forbids a silent fallback
to scripted actions after model load or inference failure.

## 2026-07-25 - Pretrained model connected to native play

Implemented the six-phase model-play integration below `poker_play/` without
editing the frozen evaluator stack or rerunning held-out evaluation. The runtime
hashes the v0.8.1 bundle and seed-1337 best checkpoint before use, streams the
root `meta.pkl` directly from the compact bundle, validates the full candidate
identity, selects CUDA BF16 only when supported and otherwise CPU FP32, builds
the frozen GPT architecture, and shares one evaluated model instance across all
automatic seats. Its prediction path softmaxes only the fixed 13 decision-token
logits at the final prefix position and uses their direct argmax.

Each bot now owns a private `LiveTrajectory` starting with only BOS and its
position. Accepted public actions and board reveals are routed to every other
perspective, while the acting bot commits its temporary observation followed by
the token for the action PokerKit actually accepted. Exact Decimal bucketing,
the 320-token no-truncation boundary, stable physical-seat mapping, omitted
opponent cards, and all-in/passive target compression match the v0.8.1
tokenizer. A bounded opt-in proof streamed one train and one validation member
from the 20 GB source archive and matched the frozen tokenizer token-for-token
and ID-for-ID without extraction or held-out-test access.

Added reproducible open-lower/closed-upper integer-chip range sampling with
stable raw and legal-intersection seeds. The repair adapter preserves the raw
distribution and sample, delegates bounds to PokerKit, visibly resamples legal
intersections, uses explicit nearest-size or passive fallbacks when necessary,
and records the executed command and committed hero token separately. Model
load or inference errors stop bot advancement; there is no passive fallback in
the production path.

The Tkinter application now performs model loading and all automatic
transitions on one background worker thread and communicates through a queue
polled by `root.after`. It shows loading and thinking states, disables the table
during pending transitions, and renders all 13 probabilities plus sizing,
legality, execution, and repair telemetry. Model-backed transcript v2 records
artifact identities, runtime configuration, sizing seeds, complete raw and
executed decisions, canonical public events, and awards; deterministic public
replay verifies those commands and awards.

The normal suite passes 77 tests with three environment-specific skips; enabling
the real-checkpoint and bounded-archive gates yields 79 passes with only the
unavailable CUDA-specific path skipped. A real CPU zero-human hand
settled with 60,000 conserved chips and zero pot, and 100 consecutive seeded
real-model hands completed with 708 decisions, a maximum observed live prefix
of 149 tokens, exact conservation, and the same shared model object throughout.

## 2026-07-26 - Ablation and model-scaling program preregistered

Added `docs/ablation_program.md` and `experiments/ablation_registry.csv` to turn
the post-baseline work into a validation-only, staged experiment program. The
unchanged seed-2027 and seed-4099 replications remain first so later differences
can be compared with natural seed variance. Hyperparameter screening keeps
learning rate, dropout, and weight decay as separate families.

The controlled capacity ladder holds data, sampler, effective batch, schedule,
and optimizer recipe fixed while testing 3.3M, 10.8M, 25.4M, and 85.3M parameter
models. The 85.3M 12-layer, 768-wide model is the current large endpoint and
must pass a bounded memory/throughput smoke before its full run. A roughly
302.5M candidate is deferred unless the 85.3M result shows continued validation
scaling without severe overfitting. The primary scientific outcome is
replay-aware validation postflop mapped-action accuracy with preregistered
overall-action, legality, and sizing guardrails. The frozen seed-1337 test
evaluation remains untouched.

## 2026-07-28 - Three-seed baseline replication completed

Completed the unchanged v0.8.1 baseline at seeds 2027 and 4099 on the target RTX
A4000 with CUDA BF16, 64-by-2 batching, and the full 8,000-step schedule. Seed
2027 selected step 4,500 at trainer validation loss 0.666936; seed 4099 selected
step 6,500 at 0.651631. Both completed checkpoints, immutable run identities,
and candidate-specific replay-aware validation reports are recorded under
`runs/` and `reports/`. The new resolved configs differ from seed 1337 only by
run ID and seed. Their train/validation file hashes match the original run;
their dataset fingerprint digest differs because current training correctly
excludes sealed test files from normal-run fingerprinting.

Replay-aware validation used all 9,180 validation decisions and did not access
the held-out test split. Postflop mapped-action accuracy was 0.633322, 0.642597,
and 0.644584 at seeds 1337, 2027, and 4099 respectively, for a mean of 0.640168
and sample standard deviation of 0.006011. Overall mapped-action accuracy was
0.773203, 0.773203, and 0.781481. Conditional sizing-range error was 0.244006,
0.220030, and 0.260870, while illegal-move counts were eight, four, and three.
The postflop action weakness and comparatively healthy conditional sizing
therefore replicate across seeds. Proceed to the baseline-size learning-rate
screen before dropout, weight decay, or capacity experiments.

The final-test JSON and freeze-manifest JSON still match their recorded hashes.
Strict frozen-file verification exposes a pre-existing clean-checkout mismatch
in `poker_pipeline/legality.py`: Git contains one fewer trailing LF byte than
the freeze manifest. Adding that byte in memory reproduces the manifest hash
exactly, and no executable code differs. The frozen source file was not edited
during these runs.

## 2026-07-28 - Learning-rate and dropout screens completed

Completed the seed-1337 baseline-size learning-rate screen at peak/minimum
rates `1e-4 / 1e-5`, the baseline `3e-4 / 3e-5`, and `6e-4 / 6e-5`. All runs
used the unchanged v0.8.1 data, 10.8M-parameter architecture, CUDA BF16,
64-by-2 batching, and 8,000-step schedule. The selected checkpoints had trainer
validation losses 0.616898, 0.679179, and 0.681213 respectively. Replay-aware
validation postflop mapped-action accuracies were 0.650215, 0.633322, and
0.635972; overall accuracies were 0.792810, 0.773203, and 0.771895. The `1e-4`
candidate improved the primary metric by 1.690 percentage points and loss by
9.17% versus baseline while satisfying the overall-action, legality, and
sizing guardrails, so `1e-4 / 1e-5` was selected.

The `1e-4` training process was interrupted after logging step 2,480 and
resumed from its atomic step-2,250 `latest.pt`. Restored model, optimizer,
scheduler, sampler, counters, and RNG state completed the schedule normally.
The metrics JSONL retains the pre-resume orphan window for auditability; the
selected checkpoint identity and replay report describe the completed resumed
run.

Then completed the dropout screen at the selected learning rate. Dropout `0`,
`0.1`, and `0.2` selected steps 6,000, 7,750, and 7,750 at validation losses
0.557760, 0.616898, and 0.671863. Their replay-aware postflop mapped-action
accuracies were 0.657834, 0.650215, and 0.647897; overall accuracies were
0.816449, 0.792810, and 0.776253. Dropout `0` reduced validation loss by 9.59%
and improved postflop accuracy by 0.762 percentage points versus dropout
`0.1`. Its illegal rate decreased from 0.000980 to 0.000654, while conditional
sizing-range error changed from 0.244578 to 0.247300. It therefore advances on
the preregistered loss rule and is the selected dropout. Dropout `0.2` did not
advance and violated the overall-action guardrail relative to the center.

Every replay evaluation covered all 9,180 validation decisions. The held-out
test split, immutable final report, access receipt, freeze manifest, and frozen
candidate identity were not accessed or revised. Candidate-specific configs
and reports are under `configs/` and `reports/`; the consolidated decision
record is `reports/hyperparameter-screen-v081/summary.md`. The next planned
screen compares weight decay `0.01` against `0.1` with `1e-4 / 1e-5` learning
rate and dropout `0` held fixed.

## 2026-07-28 - Baseline seed-variance interpretation clarified

Clarified that the seed-2027 and seed-4099 replications used exactly the same
train and validation trajectories and the same session-grouped split
assignments as seed 1337. The newer dataset fingerprint digest differs only
because normal training now fingerprints train and validation files while
excluding the sealed test files; the underlying train/validation file hashes
are identical. No data content or model-input representation changed.

The random seed controls the initial model weights, deterministic
length-aware sampler ordering and batch composition, and the sequence of
training dropout masks. Dropout remains disabled during validation and
inference. The three runs therefore measure ordinary optimization variance
rather than a data-split or representation change.

Seed 4099 is the strongest validation member of the baseline family: it
selected step 6,500 at loss 0.651631 and achieved replay-aware validation
postflop mapped-action accuracy 0.644584 and overall mapped-action accuracy
0.781481. This is a validation-only result, not evidence that seed 4099 is best
on the held-out test split. The immutable seed-1337 test candidate and report
remain unchanged.

## 2026-07-28 - Dropout generalization caveat and seed policy

The seed-1337 dropout screen establishes that dropout `0` is the strongest
observed setting for the current 10.8M-parameter model, v0.8.1 session-grouped
data partition, and selected `1e-4 / 1e-5` learning-rate schedule. It does not
establish that zero dropout will remain optimal for larger models, other random
seeds, different data partitions, or expanded datasets. Larger-capacity models
can overfit differently, random initialization and batch order can alter the
regularization tradeoff, and a changed partition or corpus can change the
effective amount and diversity of training evidence. Treat dropout `0` as a
provisional recipe tied to this controlled screen and re-evaluate
regularization when model capacity or data scope changes materially.

Seed 4099 was the strongest observed member of the unchanged baseline family,
but selecting it as the sole seed for future experiments because it performed
best would condition the experiment on favorable validation noise. That would
make subsequent gains harder to separate from seed selection and would weaken
paired comparisons against the existing seed-1337 screen.

The forward policy is therefore to use the best validated *recipe*, not the
best-performing random seed. Continue controlled first-pass screens at the
preregistered seed 1337 so their center points remain paired. Any candidate
that satisfies the advancement rule is then replicated unchanged at seeds
2027 and 4099, and conclusions use the three paired seed results. If a new seed
is introduced later, preregister it independently of its outcome and run the
relevant control recipe at that same seed. The frozen held-out test split
remains outside seed and hyperparameter selection.

## 2026-07-28 - Selected-recipe capacity ladder completed

At the user's direction, advanced the capacity ladder ahead of the remaining
weight-decay screen and based it on the strongest recent recipe: peak/minimum
learning rate `1e-4 / 1e-5`, dropout `0`, and the still-unscreened center weight
decay `0.1`. The paired center is the completed 10.8M
`hp-drop0-v081-seed1337` run. The 3.3M, 25.4M, and 85.3M runs changed only
layers, heads, and embedding width relative to that center; all retained seed
1337, complete v0.8.1 trajectories, CUDA BF16, deterministic `64 x 2`
batching, and the 8,000-step schedule.

The required 85.3M 50-step smoke completed without errors at `64 x 2`, so no
batch adjustment was needed. The full tiny, medium, and large runs all
completed 8,000 steps and selected checkpoints at steps 7,750, 6,500, and
6,000 with trainer validation losses 0.628454, 0.577291, and 0.603227.
Replay-aware validation covered all 9,180 validation decisions and did not
access the held-out test split.

Postflop mapped-action accuracy for tiny, the 10.8M center, medium, and large
was 0.646240, 0.657834, 0.646903, and 0.653859. Overall action accuracy was
0.791176, 0.816449, 0.811111, and 0.808932. Peak PyTorch CUDA allocation was
0.731, 1.572, 2.807, and 6.642 GiB, while mean post-warmup throughput was
245,316, 157,935, 97,716, and 40,298 tokens/s. The 10.8M center therefore
outperformed both larger models while using less compute and memory. Tiny is a
credible compression option but lost 1.159 postflop points and 2.527 overall
points, violating the overall-accuracy guardrail.

None of the three new sizes satisfies an advancement rule, so none advances to
seeds 2027 and 4099. Retain 10.8M as the performance/memory tradeoff, do not
run the proposed 302.5M endpoint under the current corpus, and return next to
the preregistered weight-decay screen. Exact checkpoint identities, evaluator
configs, reports, and the consolidated decision are under `runs/`, `configs/`,
and `reports/capacity-screen-v081/`.

## 2026-07-28 - Weight-decay screen completed and combined recipe selected

Completed the preregistered seed-1337 weight-decay screen at the retained
10.8M size with peak/minimum learning rate `1e-4 / 1e-5`, dropout `0`, CUDA
BF16, deterministic `64 x 2` batching, and the full 8,000-step schedule. The
new `hp-wd001-v081-seed1337` arm changed only AdamW weight decay from the
paired center's `0.1` to `0.01`. It selected step 6,500 at trainer validation
loss 0.562894; the weight-decay `0.1` center selected step 6,000 at 0.557760.

Replay-aware validation covered all 9,180 validation decisions. Weight decay
`0.01` versus `0.1` produced postflop mapped-action accuracy 0.657171 versus
0.657834, overall mapped-action accuracy 0.819172 versus 0.816449, illegal
rate 0.001089 versus 0.000654 (10 versus 6 moves), and conditional sizing
error 0.244703 versus 0.247300. The lower-decay arm therefore lost 0.066
percentage points on the primary metric and was 0.92% worse on validation
loss, while slightly improving overall accuracy and conditional sizing. It
does not satisfy either advancement rule, so weight decay `0.1` remains
selected.

The combined selected recipe is the v0.8.1 complete-trajectory data contract,
the 10.8M six-layer/six-head/384-wide model, peak/minimum learning rate
`1e-4 / 1e-5`, dropout `0`, weight decay `0.1`, 400-step warmup, 8,000
optimizer steps, and an effective batch of 128 trajectories. A concrete
one-run proposal is checked in as
`configs/pretrain_selected_v0.8.1_seed4099.json`. Seed 4099 is used there as a
pragmatic validation-conditioned candidate because it was the strongest
unchanged baseline member, not because a random seed is a transferable
hyperparameter. Scientific confirmation still requires the selected recipe
at paired seeds and a multi-seed comparison.

The held-out test split, immutable final report, access receipt, freeze
manifest, and frozen seed-1337 candidate were not accessed, rerun, or revised.
Exact weight-decay artifacts are under `runs/hp-wd001-v081-seed1337/`,
`configs/evaluator_v1_wd001.json`, and `reports/evaluator-v1-wd001/`; the
combined rationale is under `reports/selected-pretrain-v081/`.

## 2026-07-28 - Pragmatic combined-recipe seed-4099 pretrain completed

Ran the selected v0.8.1 combined recipe as
`pretrain-selected-v081-seed4099`: the 10.8M six-layer, six-head, 384-wide
model with peak/minimum learning rate `1e-4 / 1e-5`, dropout `0`, AdamW weight
decay `0.1`, 400 warmup steps, deterministic `64 x 2` trajectory batching,
CUDA BF16, complete trajectories, and an 8,000-step budget. The run completed
in 361.28 seconds with 1.58 GiB peak PyTorch CUDA allocation. Full-validation
loss selected step 7,500 at 0.570469; the final step-8,000 state had validation
loss 0.576251.

Recorded the selected checkpoint identity with SHA-256
`259b36a67cbb14b088e2d9cff3d7c9ac5ed742bf8cc289736cd169b6db509de9`,
then ran `pokergpt-replay-evaluator-v1` on all 9,180 validation decisions.
Joint decision-token accuracy was 0.789869, mapped-action accuracy was
0.815904, postflop mapped-action accuracy was 0.652534, mapped-action top-2
accuracy was 0.981808, and the illegal-move rate was 0.000871 (8 moves).
Conditional sizing-range error was 0.247668.

Relative to the unchanged seed-4099 baseline, the combined recipe reduced
validation loss by 12.46%, improved postflop mapped-action accuracy by 0.795
percentage points, and improved overall mapped-action accuracy by 3.442
points. It did not exceed the seed-1337 combined-recipe arm on validation loss
or the primary postflop metric, confirming that the old seed ranking is not a
transferable hyperparameter. Treat this as the intended pragmatic one-run
candidate; a rigorous recipe claim still requires the paired seed family.

Exact artifacts are under `runs/pretrain-selected-v081-seed4099/`,
`configs/evaluator_v1_pretrain_selected_seed4099.json`,
`reports/evaluator-v1-pretrain-selected-seed4099/`, and
`reports/selected-pretrain-v081/`. The held-out test split, immutable final
report, access receipt, freeze manifest, and frozen seed-1337 test candidate
were not accessed, rerun, or revised.

## 2026-07-28 - Best observed model and recipe recorded

The strongest observed validation combination so far is the seed-1337 run
`hp-drop0-v081-seed1337`. It uses the v0.8.1 Pluribus six-max
complete-trajectory representation, a 10,785,024-parameter model with 6
layers, 6 heads, 384-dimensional embeddings, context 320, dropout `0`, and no
attention/MLP bias. Training uses AdamW with betas `(0.9, 0.95)`, epsilon
`1e-8`, weight decay `0.1`, a cosine learning-rate schedule from `1e-4` to
`1e-5`, 400 warmup steps, deterministic CUDA BF16, an effective batch of
`64 x 2 = 128` complete trajectories, and an 8,000-step budget.

Minimum validation loss selected `best.pt` at step 6,000 with loss 0.557760.
Frozen replay-aware validation across all 9,180 decisions produced 0.657834
postflop mapped-action accuracy, 0.816449 overall mapped-action accuracy, and
an illegal-move rate of 0.000654 (6 moves). The exact selected checkpoint
SHA-256 is
`95738f3b2641b23e2d1dfcdcf0833a3286e4a58dfad06142bdbc64ebf1d20120`.

This is the current best observed model/recipe combination and the reference
center for future comparisons. It is a seed-1337 result, not proof that seed
1337 is intrinsically superior or that the same ranking holds across seeds.

## 2026-07-28 - Pluribus-named-hero-only dataset prepared

Added the derived dataset identity
`pluribus_6max_100bb_pluribus_hero_only_v1` while retaining the exact frozen
v0.8.1 10,000-hand selection and session-grouped train/validation/test
assignment. Preprocessing still streams one ZIP member at a time and replays
the complete hand, but now selects exactly the source seat named `Pluribus`
and writes no trajectory when that seat never makes a decision. Human actions
remain public context with loss mask zero; only Pluribus decisions are
supervised.

Full preparation completed under
`data/processed/pluribus_hero_only_v1/` with zero parse errors. Train,
validation, and sealed test contain 8,355/987/493 trajectories,
12,952/1,511/706 decisions, and 4,199/478/193 postflop decisions,
respectively. The maximum complete trajectory is 223 tokens, below the
unchanged block size of 320. Validation passed with zero errors and zero
pairwise session-group overlap. A compact per-trajectory provenance JSONL
proves the hero name, supervised actor names, source member, hand, seat, and
split group against the binary counts.

Sizing representatives are medians of Pluribus training targets only. The full
pass established that Pluribus has zero `RANGE_10_TO_20` targets across all
three splits. To avoid importing human values or inventing a fallback, that
token remains in the unchanged 105-token vocabulary as context but is excluded
from this dataset's decision-output set and representative map. Every other
observed Pluribus sizing output has a training-derived representative.

Checked in `configs/pluribus_hero_only_v1_seed4099.json` for the compute-matched
first run: the selected 10.8M architecture, `1e-4 / 1e-5` cosine learning
rate, dropout `0`, weight decay `0.1`, deterministic `64 x 2` batching, and
8,000 steps. Seed 4099 matches the pragmatic combined-recipe candidate for a
paired first comparison. The new run has not yet been started. Its primary
evaluation is Pluribus-only validation; human-perspective validation is a
later transfer diagnostic, and equally sized human-only and mixed-player
controls remain required to separate player identity from reduced data volume.

## 2026-07-28 - Pluribus-named-hero-only seed-4099 training completed

Ran the compute-matched named-hero experiment
`pluribus-hero-only-v1-seed4099` with the selected 10.8M architecture,
peak/minimum learning rate `1e-4 / 1e-5`, dropout `0`, weight decay `0.1`,
deterministic CUDA BF16, `64 x 2` complete-trajectory batching, and the full
8,000-step schedule. The run completed in 341.77 seconds with 1.44 GiB peak
PyTorch CUDA allocation and no runtime or checkpointing errors.

Validation loss selected `best.pt` at step 2,000 with loss 0.807628. The final
step-8,000 validation loss was 2.440574, while the contemporaneous training
loss was 0.010822 and training decision accuracy was 0.995692. The
compute-matched schedule therefore substantially overfits the smaller
named-hero corpus; the completed schedule is retained as specified rather than
retrospectively early-stopped.

Replay-aware evaluation of `best.pt` covered all 1,511 Pluribus-only validation
decisions. Joint token accuracy was 0.720715, mapped-action accuracy was
0.752482, mapped-action top-2 accuracy was 0.967571, and the illegal-move rate
was 0.003309 (5 moves). Across the 478 postflop decisions, mapped-action
accuracy was 0.642259. Conditional sizing-range error was 0.390244.

The selected checkpoint SHA-256 is
`1e0353e89be1c058c8647297480d3e3920f121d8d71c4ca0c5ce804348f09939`;
the dataset fingerprint is
`edd478974e98b92bb641346df3bc7b9ef05a4e814e41c8df6fe658625e765a2d`;
and the compact artifact bundle SHA-256 is
`db95109893f800a0db260a8e7a93b717fb64dc96ee75e0a186c6c178232e2d5f`.
Exact validation reports are under
`reports/evaluator-v1-pluribus-hero-only-seed4099/`, and the consolidated
training summary is under `reports/pluribus-hero-only-v1/`.

The held-out test split was not evaluated with the model. This one run is a
compute-matched descriptive result, not evidence separating player identity
from data volume. Equally sized human-only and mixed-player controls remain
required; human-perspective validation remains a transfer diagnostic.

## 2026-07-29 - Postflop enrichment ladder completed

Implemented a deterministic cohort builder over the validated v0.8.1 prepared
binaries. Under the locked representation, each `CURRENT_BOARD` token marks
one hero postflop decision, allowing cohorts to be derived without another raw
ZIP pass. The builder preserves complete trajectories, retains all 9,512
postflop-actor trajectories and all 25,296 postflop training decisions, and
adds a stable nested prefix of preflop-only trajectories for target shares.
It proves every derived trajectory byte-for-byte against the source. Natural
validation is copied byte-identically, while sealed test binaries are
intentionally absent.

Generated three training cohorts: 40% with 36,090 trajectories and 63,240
decisions; 50% with 23,866 trajectories and 50,592 decisions; and the
postflop-actor-only extreme with 9,512 trajectories, 35,775 decisions, and a
70.7086% postflop share. All 66 tests passed after adding cohort construction
and alignment coverage.

Ran all three arms for the complete 8,000-step seed-4099 selected recipe:
10.8M parameters, `1e-4 / 1e-5`, dropout 0, weight decay 0.1, deterministic
CUDA BF16, and `64 x 2` complete-trajectory batches. The 40% arm selected step
7,000 at natural-validation loss 0.568653; 50% selected step 5,000 at 0.670645;
and the extreme selected the first step-250 checkpoint at 3.302105, with final
loss rising to 6.135055. Fixed compute caused approximately 28.38, 42.90, and
107.40 decision epochs respectively, versus 20.43 for the natural control.

Replay-aware natural validation found postflop mapped-action accuracy
0.658827, 0.655846, and 0.616761 for 40%, 50%, and the extreme, versus
0.652534 for the natural seed-4099 control. The 40% arm also improved preflop
to 0.898718 and overall accuracy to 0.819826, but illegal moves rose from 8 to
23 and conditional sizing error worsened to 0.255092. Its +0.629-point
postflop gain and 0.32% loss improvement do not meet the preregistered +1-point
or 1% advancement rules. The 50% arm lost 5.356 preflop points and the extreme
collapsed to 0.229184 preflop and 0.356645 overall action accuracy. No arm
advances.

Another workspace cross-validation task shared the GPU during portions of
these runs. Deterministic checkpoints and metrics remain valid, but throughput
and wall-clock values are excluded. The 50% arm was deliberately stopped after
an atomic step-250 checkpoint when contention was first detected, then resumed
with full optimizer, scheduler, sampler, counter, and RNG restoration.

The result confirms the future-conditioning caveat: selecting a trajectory
because the hero later acts postflop changes the retained preflop policy
distribution. Future postflop emphasis should use natural-population
trajectory oversampling or street-aware loss weighting rather than stronger
filtering. Exact identities and reports are under
`reports/postflop-enrichment-v1/`. The frozen held-out test, final report,
access receipt, and evaluator identity were not accessed or changed.

## 2026-07-29 - Session-grouped split robustness suite started

Preregistered `session-cv-v1` to measure validation-session robustness without
revising or accessing the frozen held-out test. A deterministic allocator
partitions all 88 session groups from the original train/validation pool into
five disjoint validation folds. Every exploratory group appears in validation
exactly once. The original four test groups and 500 test hands remain locked in
every selection.

Fold validation sizes are 1,893, 1,891, 1,892, 1,912, and 1,912 hands across
18, 17, 17, 18, and 18 session groups. All five streamed artifact preparations
completed with zero parse errors and passed the standard artifact validator.
The prepared test token, index, and loss-mask files are byte-identical to the
frozen v0.8.1 release in every fold.

The paired comparison trains the original baseline recipe and the selected
`1e-4 / 1e-5`, dropout-0 recipe on every fold at the same seed 4099 and fixed
8,000-step budget. Primary evaluation is replay-aware validation postflop
mapped-action accuracy. The held-out test is not model-evaluated. Training
throughput will not be compared for any runs that overlap other GPU workloads.

## 2026-07-29 - Session-grouped split robustness suite completed

All ten paired `session-cv-v1` runs completed their full 8,000-step schedules
and were replay-evaluated on validation only. Across the five folds, the
original baseline recipe achieved mean postflop mapped-action accuracy
0.644727 with sample standard deviation 0.008016. The selected `1e-4 / 1e-5`,
dropout-0 recipe achieved 0.652385 with sample standard deviation 0.004241.
The mean paired improvement was 0.007658, and the selected recipe improved the
postflop metric in all five folds.

Mean overall mapped-action accuracy improved from 0.782133 to 0.810137, while
mean best validation loss fell from 0.656514 to 0.588013. Conditional
sizing-range error improved from 0.249475 to 0.237816. Mean illegal-move rate
rose from 0.000895 to 0.001156, a paired increase of 0.000261; the selected
fold-4 checkpoint produced 48 illegal moves and remains an explicit
fold-specific stability warning.

The result supports that the selected recipe's direction is not an artifact of
the original seven validation sessions. Its mean 0.766-point postflop gain is
nevertheless below the preregistered one-point advancement threshold, so the
postflop magnitude remains modest even though validation loss and overall
action accuracy improve strongly. Throughput and wall-clock comparisons are
excluded because the postflop-enrichment task shared the GPU during part of the
suite.

Exact per-fold and aggregate reports are under `reports/session-cv-v1/`. Every
one of the 88 exploratory groups appeared in validation exactly once. The
original four test groups, frozen final report, access receipt, and evaluator
identity were not accessed or changed.
