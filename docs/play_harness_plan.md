# PokerGPT interactive play harness plan

## Product objective

Build a lightweight native six-handed Texas Hold'em desktop application where a
user can choose how many seats are controlled by humans and how many are
controlled by the pretrained PokerGPT model. All human actions are entered
through the same table interface. PokerGPT actions run automatically and are
displayed as part of the public action feed. The program runs as one local
Python process without a web server, browser, port, account, or network
connection.

The application is not just a model demo. It needs four cooperating layers:

1. an authoritative poker engine;
2. a live player-perspective trajectory encoder;
3. controller and legality adapters for humans and PokerGPT;
4. a native local interactive table UI.

One session may play several hands, but every hand is independent. At the start
of every hand all six seats reset to 100 BB, preserving the Pluribus training
contract. Bankrolls and eliminations do not carry between hands.

## Fixed first-release scope

- Six occupied seats.
- No-limit Texas Hold'em.
- 100 BB starting stack at every seat for every hand.
- 0.5/1 BB blinds, no ante, and no straddle.
- Zero through six human-controlled seats; PokerGPT fills the remainder.
- One pretrained v0.8.1 checkpoint shared by all bot seats initially.
- One native desktop window controlling setup, play, and results.
- Complete hands through fold termination or showdown.
- A new hand resets stacks and all per-hand model trajectories.
- Dealer button rotates one physical seat clockwise between hands unless a fixed
  button is selected for a reproducible test.

Tournament play, persistent bankrolls, variable table sizes, remote multiplayer,
and alternative stack depths remain outside the first release.

## Core architecture

### Authoritative engine state

Use PokerKit behind a narrow adapter for dealing, action order, betting-round
completion, legal actions and sizes, minimum raises, raise reopening, all-in
under-raises, side pots, showdown, and settlement.

The engine state is the only authoritative game state. Neither the browser nor
the model trajectory builder is allowed to advance the hand independently.

Use integer engine chips with 100 units per BB:

- small blind: 50;
- big blind: 100;
- starting stack: 10,000;
- display unit: divide by 100 to show BB.

This permits exact 0.01-BB actions without floating-point poker arithmetic.
Model-facing ratios and normalization continue to use `Decimal`.

### Event journal

After every accepted engine transition, append one canonical event:

- hand started and positions assigned;
- private cards dealt;
- public board revealed;
- player folded, checked, called, bet, or raised;
- player became all-in;
- pot awarded and hand completed.

The event journal drives trajectory updates, UI updates, transcripts, and replay.
It stores absolute physical seat IDs. Relative `PLAYER_*` identities are derived
separately for each model perspective.

### Per-seat trajectory state

Maintain a distinct `LiveTrajectory` for every PokerGPT-controlled seat. It owns:

- the seat's private hole cards;
- the seat's position token for this hand;
- its absolute-to-relative player mapping;
- all committed v0.8.1 tokens up to the latest executed event;
- the checkpoint vocabulary and `block_size`.

For a bot decision:

1. Copy the committed trajectory prefix.
2. Append the exact decision observation from current engine state:
   `<PLAYER_1_DECISION>`, hero cards, nonempty board, pot, call amount, and
   active/all-in stack-to-pot states.
3. Stop immediately before the decision token.
4. Run one model forward pass.
5. Decode only the fixed decision-token distribution.

The inference prefix is temporary. Once an action has been executed, commit the
token representing the **executed** hero action to that bot's trajectory.
Commit the executed public action to every other bot's trajectory.

The raw predicted token and raw sampled size remain in telemetry, but cannot be
committed as history if legality repair caused a different table action. Future
predictions must describe what actually happened.

Do not random-crop or truncate an overlength live trajectory. Stop the hand with
a clear diagnostic if a prefix exceeds 320 tokens.

### Shared tokenizer primitives

Refactor token emission from `PokerTokenizer` into shared pure helpers used by
both preprocessing and live play:

- relative player identity;
- hero-position token;
- public action event;
- board reveal;
- decision observation;
- executed hero decision token.

An equivalence test must replay stored PHH hands and prove that live prefixes are
token-for-token identical to the corresponding offline training prefixes.

## Seat and position logic

Controllers belong to physical seats, not permanently to poker positions.

For each new hand:

1. Select the dealer-button seat.
2. Assign button, small blind, and big blind clockwise.
3. Derive UTG, hijack, and cutoff from the six-seat order.
4. Give every bot trajectory the position token for its current role.
5. Let PokerKit determine the next actor:
   - preflop begins with UTG;
   - postflop begins with the first active seat clockwise from the button;
   - folded and all-in seats are skipped as required.
6. After settlement, rotate the dealer one seat clockwise.
7. Reset all stacks to 100 BB and create new trajectories for the next hand.

The UI setup screen may initially assign humans automatically to seats 1 through
`N`, with bots filling the remainder. A seat editor should also allow explicit
human/bot assignment before a hand begins.

Controller types cannot change during a hand.

## PokerGPT prediction contract

Load
`artifacts/checkpoints/pokergpt-pluribus-v0.8.1-seed1337-best.pt` once and share
the immutable model instance among all bot controllers. Every bot still has its
own token context and decoding RNG.

The default action decoder should match the frozen evaluator:

1. renormalize over the 13 decision tokens;
2. choose the highest-probability decision token;
3. show the selected token and probabilities in the UI.

Optional sampled action selection can be added later as an explicit mode. It
must not be confused with random sizing inside an already selected range token.

Compressed actions decode from state:

- `ACTION_FOLD` becomes fold;
- `ACTION_PASSIVE` becomes check when nothing is owed, otherwise call;
- `RANGE_*` becomes bet when there is no current wager, otherwise raise;
- `ACTION_ALL_IN` contributes the full remaining stack as the appropriate
  call, bet, or raise.

## Random sizing inside the output interval

Do not use the training-derived median representative as the play amount.
For interactive play, each `RANGE_*` prediction samples an amount from the exact
interval named by the token.

The buckets are open on the lower edge and closed on the upper edge. For example,
`RANGE_0.5_TO_0.75` means:

```text
0.5 * pot < incremental contribution <= 0.75 * pot
```

With integer chips:

```text
first_chip = floor(lower_ratio * pot_chips) + 1
last_chip  = floor(upper_ratio * pot_chips)
raw_contribution = uniform_integer(first_chip, last_chip)
```

Use a session seed plus hand number, seat, and decision index to derive a
reproducible sizing RNG. The transcript records the predicted token, interval,
seed, sampled ratio, and sampled incremental contribution.

If no integer chip exists inside the interval, record the empty raw interval and
send the decision to legality repair.

`ACTION_ALL_IN` is exact and does not use range sampling.

## Legality and execution

Legal actions and legal size bounds come from the authoritative engine and are
mirrored into the existing `LegalityState` contract. They are never encoded into
the model input and do not change the raw model distribution.

Every bot turn produces two records:

### Raw prediction

- complete decision-token probabilities;
- selected raw token;
- mapped fold/check/call/bet/raise intent;
- raw range interval;
- randomly sampled raw contribution;
- action-legality and size-legality result.

### Executed decision

- engine operation actually applied;
- executed incremental contribution and raise-to amount;
- whether repair was required;
- repair reason;
- token committed to the acting bot's future trajectory.

Default interactive repair policy:

1. If the raw action and sampled size are legal, execute them unchanged.
2. If the aggressive action is available but the sampled amount is illegal,
   intersect the predicted interval with the engine's legal contribution range
   and sample uniformly from that legal integer intersection.
3. If the predicted interval contains no legal size, use the nearest legal
   contribution, bounded by the remaining stack, and mark it as repaired outside
   the predicted interval.
4. If aggression itself is unavailable, call when chips are owed; otherwise
   check.
5. If fold is predicted when checking is free, execute check.
6. `ACTION_PASSIVE` naturally resolves to check or call and should normally need
   no repair.

The UI always displays the model prediction. When repair occurs it also displays
the legal executed action, for example:

```text
PokerGPT predicted RANGE_0_TO_0.25 and sampled 0.18 pot.
Minimum legal raise was 0.42 pot; executed the minimum raise.
```

This preserves honest illegality telemetry while keeping a playable table.
A strict diagnostic mode may stop instead of repairing.

## Human controller

When a human seat is active, the backend sends a sanitized player view containing:

- that seat's private cards;
- board, pot, stacks, positions, and public action history;
- amount to call;
- legal action buttons;
- minimum and maximum legal bet/raise sizes.

The desktop UI submits one typed command to the framework-free harness boundary.
The authoritative engine revalidates it against current state before execution.
The view is never trusted to enforce legality.

For several humans sharing one physical screen, use pass-and-play privacy:

1. hide all private cards;
2. display "Pass control to Seat X";
3. require confirmation;
4. reveal only Seat X's cards and controls;
5. hide them immediately after submission.

A clearly labeled developer mode may reveal all cards for testing. Normal play
must not expose another human's or a bot's cards before showdown.

## Lightweight local desktop interface

Use Python's built-in Tkinter toolkit for the first release. The engine,
framework-free harness state, controllers, and UI run in one process. This keeps
startup to a normal script or double-clickable Windows launcher and adds no UI,
server, browser, or networking dependency.

The desktop view never contains poker rules. It renders sanitized snapshots and
sends user intent to the harness state layer, which delegates legal validation
and execution to the engine.

### Setup screen

- human-player count from 0 to 6;
- derived bot-player count;
- optional per-seat controller editor;
- checkpoint selection, initially fixed to v0.8.1 seed 1337;
- action decoding mode;
- random seed;
- fixed or rotating button;
- start-hand button.

### Table screen

- six seats arranged around the table;
- player type, physical seat, current position, stack, and status;
- dealer, small-blind, and big-blind markers;
- board and pot;
- current actor highlight;
- public action feed;
- human action controls when applicable;
- automatic PokerGPT turn progress;
- PokerGPT prediction display with token, sampled sizing interval/amount,
  confidence, legality, and executed action.

### Hand-complete screen

- showdown cards where applicable;
- winning hand and pot awards;
- ending stacks for the completed hand;
- explicit notice that stacks reset for the next hand;
- replay/download transcript;
- next-hand button.

The backend should serialize state changes through one session command queue so
two browser events cannot act on the same turn.

## Proposed modules

- `play_poker.py`: launch the native desktop program.
- `play_poker.bat`: double-clickable Windows launcher.
- `poker_play/config.py`: session and seat configuration.
- `poker_play/engine.py`: PokerKit adapter and sanitized snapshots.
- `poker_play/events.py`: canonical event and transcript types.
- `poker_play/positions.py`: seat/button/position mapping.
- `poker_play/trajectory.py`: private incremental v0.8.1 contexts.
- `poker_play/inference.py`: checkpoint loading and decision distribution.
- `poker_play/sizing.py`: exact interval sampling and chip quantization.
- `poker_play/legality.py`: raw checking and deterministic repair.
- `poker_play/controllers.py`: human, PokerGPT, and scripted test controllers.
- `poker_play/session.py`: serialized hand state machine.
- `poker_play/harness.py`: framework-free controller, privacy, and view-state boundary.
- `poker_play/desktop.py`: native Tkinter setup, table, action, telemetry, and result views.

## Implementation phases

### Phase 1: engine and state machine

- Pin and wrap PokerKit.
- Implement fixed six-max configuration, position rotation, complete-hand flow,
  settlement, and 100-BB reset.
- Drive deterministic hands with scripted controllers.

### Phase 2: live trajectory adapter

- Extract shared tokenizer primitives.
- Build private per-bot trajectories from engine events.
- Prove offline/live token equivalence and private-card isolation.
- Load the v0.8.1 checkpoint and run one real bot decision.

### Phase 3: prediction, random sizing, and legality

- Match frozen evaluator token argmax.
- Implement exact seeded interval sampling.
- Add raw legality checks, legal-range intersection, execution repair, and
  executed-history token commitment.
- Test minimum raises, all-in under-raises, action reopening, and empty legal
  interval intersections.

### Phase 4: application state and human control

- Implement session commands and sanitized player snapshots.
- Support zero through six humans.
- Add pass-and-play privacy and stale/double-action rejection.

### Phase 5: native table UI

- Build setup, table, prediction, action, and result views.
- Stream bot decisions and public actions automatically.
- Make legality repair visible rather than silent.

### Phase 6: replay and hardening

- Write deterministic JSON transcripts.
- Replay seeded hands and human inputs.
- Add CPU and CUDA bot paths and native UI interaction tests.

## Required tests

- Every mixture from zero to six humans fills exactly six seats.
- Controller assignment remains attached to seats while positions rotate.
- Preflop and postflop action order is correct.
- Every hand begins with six 100-BB stacks regardless of the previous result.
- A bot sees only its own hole cards.
- Live model prefixes exactly match offline v0.8.1 prefixes.
- Executed, not illegal raw, actions are committed to future model history.
- Range samples always satisfy the token's open-lower/closed-upper interval.
- Equal seeds reproduce equal range samples and transcripts.
- Legal-intersection sampling never leaves the predicted interval.
- Repair telemetry preserves the original raw prediction.
- Minimum-raise, under-raise, reopen, side-pot, and showdown behavior agree with
  the engine.
- Human commands are revalidated server-side.
- Multiple humans on one display do not see one another's private cards.
- Context overflow fails without truncation.

## First usable milestone

The first useful vertical slice is:

1. one human and five PokerGPT seats;
2. a fixed seeded deal and fixed button;
3. complete terminal-to-showdown engine flow;
4. exact live trajectory generation for all five bots;
5. automatic argmax model decisions;
6. uniformly sampled sizes inside predicted intervals;
7. visible legality repair;
8. a basic native desktop table;
9. stack reset and button rotation for the next independent hand.

After that slice is correct, generalizing the setup screen to every human/bot
mixture is primarily controller configuration and privacy work rather than a
change to poker or model semantics.

The implementation-ready plan for replacing the temporary automatic policy with
the immutable v0.8.1 pretrained model is in
`docs/play_harness_model_integration_plan.md`.
