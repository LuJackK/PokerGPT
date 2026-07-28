# PokerGPT pretrained-model play integration plan

## Objective

Replace the desktop harness's temporary passive bot policy with the immutable
PokerGPT v0.8.1 seed-1337 model while preserving:

- the authoritative PokerKit engine;
- exact v0.8.1 causal player-perspective inputs;
- raw, unmasked model predictions;
- reproducible range sizing;
- visible legality repair;
- pass-and-play privacy;
- one-process native desktop execution;
- the frozen evaluator, its reports, candidate identity, and test receipt.

The completed program must load the model once, maintain a private trajectory
for each bot seat, run the frozen evaluator's decision-token argmax, execute the
result through the engine, and show both the raw prediction and the action that
actually reached the table.

## Local artifact identities

The integration is pinned to:

- checkpoint:
  `artifacts/checkpoints/pokergpt-pluribus-v0.8.1-seed1337-best.pt`;
- checkpoint SHA-256:
  `1D5F7C7D47B9ECFDB67A85BE36ABEF8A0F3013C96D037818083B34C0E76E17EF`;
- optimizer step: `7750`;
- training bundle: `artifacts/pokergpt-pluribus-v0.8.1.zip`;
- bundle SHA-256:
  `07588049AD6F1F89AC34AFF424B10DC72BB93BAF2BD53854C76E4BE9EAA31BD4`;
- pipeline version: `0.8.1`;
- format: `pluribus_6max_100bb_spr_position_single_decision_v5`;
- vocabulary size: `105`;
- context limit: `320`;
- decision vocabulary: the fixed 13 v0.8.1 decision tokens.

The loose `data/processed/meta.pkl` currently belongs to the legacy v0.8.0
production directory and must not be used for play inference. Read only the
small `meta.pkl` member directly from the v0.8.1 ZIP with `zipfile`; do not
extract the bundle and never extract the raw hand-history archive.

## Immutability boundary

Do not modify any file listed in
`reports/evaluator-v1/freeze_manifest.json`. In particular, leave these frozen
implementation files untouched:

- `poker_model/model.py`;
- `poker_model/checkpoint.py`;
- `poker_model/decision.py`;
- `poker_model/legality.py`;
- `poker_model/evaluator.py`;
- `poker_pipeline/tokenizer.py`;
- `poker_pipeline/phh.py`;
- `poker_pipeline/legality.py`.

New play modules may import and reuse their public functions. Add play-specific
behavior below `poker_play/` and prove it agrees with the frozen code. Do not
rerun the held-out test split or revise its reports.

## Target module layout

### `poker_play/model_runtime.py`

Own one immutable model instance shared by every bot:

- stream and validate v0.8.1 metadata from the compact bundle;
- hash and validate the checkpoint and bundle before loading;
- load the trusted checkpoint with the frozen `load_checkpoint`;
- validate step, seed, model configuration, dataset fingerprint, vocabulary,
  block size, pipeline version, and format;
- construct `GPT(GPTConfig(**checkpoint["model_config"]))`;
- load weights, move to the selected device, and call `eval()`;
- choose CUDA plus BF16 when available, otherwise CPU plus FP32;
- run under `torch.inference_mode()` and the appropriate autocast context;
- expose `predict(prefix_ids) -> RawPrediction`;
- load at most once per application process.

`RawPrediction` contains all 13 normalized decision-token probabilities, the
highest-probability token, mapped five-way intent, device, precision, inference
duration, checkpoint identity, and prefix length.

The selection rule must match the frozen evaluator exactly:

1. take the logits at the final prefix position;
2. select the 13 decision-token logits using the v0.8.1 metadata;
3. softmax only those logits;
4. choose the direct token argmax.

Do not use `predict_decision_token` with its default grouped-greedy behavior,
because that is not the frozen evaluator's policy. Do not mask illegal actions
before the argmax.

### `poker_play/trajectory.py`

Implement a private `LiveTrajectory` for each model-controlled physical seat.
It owns:

- hero physical seat and current position;
- hero hole cards;
- absolute-seat-to-relative-player mapping;
- committed token strings and IDs;
- decision count;
- v0.8.1 metadata and 320-token limit.

At hand start, commit only:

```text
<BOS> POSITION_*
```

The engine's fixed blind posts are not public action tokens. Private deal events
are never committed as public events.

For each board reveal, commit:

```text
BOARD_REVEAL COUNT_* CARD_*
```

For each executed action by another seat, commit:

```text
PLAYER_* ACTION_*
[AMOUNT_BB RANGE_* AMOUNT_POT RANGE_*]
```

Use exact `Decimal` arithmetic. `AMOUNT_BB` is the incremental contribution
divided by 100 chips. `AMOUNT_POT` is the same contribution divided by
`max(pot_before_action, 100)`, matching the frozen PHH replay.

Immediately before a bot decision, build—but do not yet commit—the temporary
observation:

```text
<PLAYER_1_DECISION>
PLAYER_1_HOLE_CARDS CARD_* CARD_*
[CURRENT_BOARD COUNT_* CARD_* ...]
POT_SIZE_BB RANGE_*
TO_CALL_BB RANGE_*
PLAYER_* STATUS_* [STACK_POT RANGE_*]
...
```

Iterate physical seats in stable seat order when emitting player states, and
map each to its hero-relative `PLAYER_*` token. Skip folded players. Emit no
stack token for all-in players.

After execution:

- the acting bot commits the temporary observation followed by the token for
  the action that actually executed;
- every other bot commits the executed public action;
- no trajectory ever commits an illegal raw prediction that was repaired.

Executed hero-token mapping is:

- fold -> `ACTION_FOLD`;
- check or call, including an all-in call -> `ACTION_PASSIVE`;
- aggressive full-stack contribution -> `ACTION_ALL_IN`;
- other bet or raise -> the executed contribution/pot `RANGE_*` token.

Reject a decision before inference if its complete temporary prefix is longer
than 320 tokens. Never crop, truncate, or concatenate hands.

### `poker_play/trajectory_manager.py`

Own the per-hand collection of bot trajectories:

- create one trajectory for each bot seat after a deal;
- route every accepted engine event to every relevant perspective;
- prepare one actor's temporary inference prefix;
- commit the executed actor result atomically after engine acceptance;
- discard all trajectories when the next independent hand starts.

The manager must never expose one bot's cards through another bot's trajectory
or through a normal human snapshot.

### `poker_play/sizing.py`

Sample exact integer-chip contributions for `RANGE_*` predictions.

For an interval `(lower, upper]` and current pot in chips:

```text
first_chip = floor(lower * pot_chips) + 1
last_chip  = floor(upper * pot_chips)
```

Sample uniformly from `[first_chip, last_chip]`. Derive a stable local RNG seed
from:

```text
session_seed, hand_number, physical_seat, decision_index, "raw"
```

Use a distinct `"legal-intersection"` suffix when repair requires resampling
inside the legal intersection. Record the derived seed, interval, sampled
amount, and sampled ratio. `ACTION_ALL_IN` is exact and bypasses range sampling.

If the integer interval is empty, preserve that fact in raw telemetry and send
the decision to repair.

### `poker_play/repair.py`

Convert a raw prediction into one engine command without changing the recorded
raw distribution.

Use `HoldemEngine.legal_actions()` as the execution authority:

1. execute an unchanged legal raw action and size;
2. if aggression is available but the raw size is illegal, intersect the
   predicted integer interval with the engine's minimum/maximum contribution;
3. uniformly resample from a nonempty legal intersection;
4. otherwise choose the nearest legal aggressive contribution and mark it as
   outside the predicted interval;
5. if aggression is unavailable, call when chips are owed, otherwise check;
6. if fold is selected when checking is free, execute check;
7. resolve `ACTION_ALL_IN` as an all-in call when the stack does not exceed the
   call, otherwise as the appropriate bet or raise.

Return separate immutable records:

- `RawDecision`: probabilities, selected token, mapped intent, raw interval,
  raw sample, raw legality, and diagnostic reason;
- `ExecutedDecision`: engine operation, contribution, raise-to amount, committed
  hero token, repair flag, and repair reason.

### `poker_play/controllers.py`

Add `PokerGPTController` as the production automatic-seat controller. It
coordinates:

1. temporary decision-prefix construction;
2. model inference;
3. raw sizing;
4. legality inspection and repair;
5. engine action application;
6. executed-history commitment;
7. telemetry publication.

Keep a deterministic scripted controller for tests. Remove the temporary
passive controller from the default application path. A model-load or inference
failure must stop automatic play with an actionable error; it must never
silently fall back to the passive policy.

### Existing module changes

`poker_play/engine.py`:

- include exact `pot_before_action`, actor stack before action, and executed
  contribution in accepted action events;
- expose any additional read-only state required for exact decision
  observations;
- keep PokerKit as the only source of action order and legal bounds.

`poker_play/harness.py`:

- accept a controller/runtime bundle;
- replace `_run_bots()` with serialized `PokerGPTController` advancement;
- attach raw/executed telemetry to sanitized snapshots and transcripts;
- preserve expected-event-sequence rejection;
- reset trajectories but not the shared model between hands.

`poker_play/desktop.py`:

- show a model-loading state before the first hand;
- show actual checkpoint identity, device, precision, and readiness;
- keep the window responsive while model loading and inference run;
- show the current bot seat as thinking;
- render all 13 probabilities, selected token, sampled interval/amount, raw
  legality, executed action, and repair reason;
- disable human controls while an automatic transition is pending;
- surface missing PyTorch, missing/corrupt artifacts, context overflow, and
  inference failure as explicit dialogs.

Run model work on a background worker thread and communicate with Tkinter
through a thread-safe queue polled with `root.after(...)`. Never update Tkinter
widgets from the worker. The application remains one local process.

`requirements-play.txt`:

- retain `pokerkit==0.7.4`;
- add the PyTorch runtime requirement needed to execute the checkpoint;
- document CPU installation and the appropriate CUDA wheel for the target
  machine.

## Implementation phases and gates

### Phase 1: artifact and runtime loader

Implement metadata streaming, identity checks, device/precision selection, model
construction, and one real forward pass.

Gate:

- corrupt or mismatched checkpoint/bundle is rejected before model use;
- the validated checkpoint reports step 7750 and seed 1337;
- one known validation prefix produces the same 13 probabilities and argmax as
  the frozen evaluator path within the selected precision's tolerance;
- a second controller reuses the same model object.

### Phase 2: live trajectory encoding

Implement `LiveTrajectory` and the trajectory manager without connecting it to
automatic execution yet.

Gate:

- replay bounded train and validation PHH members only;
- compare every live decision prefix and executed token against
  `PokerTokenizer.encode_trajectory`;
- require token-for-token and ID-for-ID equality;
- verify no opponent hole card appears in any perspective;
- verify context overflow fails without truncation.

Do not use or rerun the held-out test split for this proof.

### Phase 3: sizing and repair

Implement deterministic interval sampling and the engine repair adapter.

Gate:

- every range sample satisfies the open-lower/closed-upper interval;
- equal seed material reproduces equal raw and repaired samples;
- legal-intersection samples satisfy both model interval and engine bounds;
- empty intervals and outside-interval repairs remain visible;
- minimum raise, all-in call, all-in under-raise, closed action, and fold-when-
  checking-free cases execute correctly;
- the original raw prediction is unchanged by repair.

### Phase 4: controller integration

Connect the runtime, trajectories, sizing, repair, engine, and harness.

Gate:

- one seeded bot decision matches the frozen evaluator argmax;
- the acting bot commits the executed hero token;
- every other bot commits the same action as public history;
- a deliberately repaired decision affects future context only through the
  executed action;
- a zero-human seeded hand completes with 60,000 conserved chips and zero pot;
- a scripted one-human/five-bot hand completes and is deterministic.

### Phase 5: responsive desktop integration

Move model loading and automatic turns off the Tkinter thread, then replace all
temporary-policy copy and telemetry.

Gate:

- the UI remains responsive during load and CPU/CUDA inference;
- no human action is accepted during a bot transition;
- pass-and-play still reveals only the current human's cards;
- model probability, sizing, legality, repair, and execution records are
  visible;
- missing dependencies or artifacts produce an actionable error and no fake bot
  action.

### Phase 6: transcript and hardening

Version the transcript for model-backed play and add deterministic replay.

Record:

- checkpoint and bundle hashes;
- model configuration, device, and precision;
- session and derived sizing seeds;
- per-seat decision index;
- complete raw probability vector;
- selected token and interval sample;
- raw legality;
- executed engine command;
- repair reason;
- committed hero token;
- canonical public events and awards.

Gate:

- replaying the same seed and human inputs reproduces the transcript's public
  actions and awards;
- 100 seeded zero-human hands complete without invariant failures;
- model memory is stable across repeated independent hands;
- CPU and CUDA smoke paths pass where available;
- all evaluator freeze-manifest hashes remain unchanged.

## Test additions

- `test/test_play_model_runtime.py`
- `test/test_play_trajectory.py`
- `test/test_play_sizing.py`
- `test/test_play_repair.py`
- `test/test_play_model_controller.py`
- native desktop smoke coverage using a fake runtime;
- an opt-in real-checkpoint CPU smoke;
- an opt-in CUDA smoke on the RTX A4000.

The equivalence test must remain bounded and stream archive members one at a
time. It must use train/validation selections only. No test may extract
`poker-hand-histories.zip`.

## Completion criteria

The integration is complete only when:

1. the desktop reports the validated v0.8.1 checkpoint as loaded;
2. every automatic seat uses the shared real model rather than the passive
   policy;
3. every bot has an exact private live trajectory;
4. raw predictions match frozen evaluator argmax semantics;
5. random range sizing is reproducible and interval-correct;
6. repairs are legal, explicit, and preserve raw telemetry;
7. future context commits executed actions only;
8. full seeded hands settle with exact chip conservation;
9. the native program remains single-process and requires no server or browser;
10. the evaluator, held-out reports, access receipt, candidate identity, and
    all frozen file hashes are unchanged.
