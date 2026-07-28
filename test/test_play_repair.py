from __future__ import annotations

from poker_play.engine import ActionType, LegalActions
from poker_play.repair import repair_decision
from poker_play.sizing import sample_token


def legal(
    *,
    to_call: int = 100,
    actions: tuple[ActionType, ...] = (
        ActionType.FOLD,
        ActionType.CALL,
        ActionType.RAISE,
    ),
    minimum: int | None = 200,
    maximum: int | None = 10_000,
    stack: int = 10_000,
) -> LegalActions:
    return LegalActions(
        seat=4,
        actions=actions,
        to_call=to_call,
        current_bet=100 if to_call else 0,
        street_contribution=0,
        remaining_stack=stack,
        minimum_aggressive_contribution=minimum,
        maximum_aggressive_contribution=maximum,
    )


def resolve(token: str, state: LegalActions, sample=None):
    return repair_decision(
        seat=4,
        selected_token=token,
        mapped_intent="RAISE",
        probabilities={token: 1.0},
        raw_sample=sample,
        legal=state,
        pot_chips=150,
        session_seed=13,
        hand_number=1,
        decision_index=0,
    )


def test_fold_when_checking_free_becomes_check() -> None:
    raw, executed = resolve(
        "ACTION_FOLD",
        legal(
            to_call=0,
            actions=(ActionType.CHECK, ActionType.BET),
            minimum=100,
        ),
    )
    assert not raw.raw_legal
    assert executed.operation is ActionType.CHECK
    assert executed.committed_hero_token == "ACTION_PASSIVE"
    assert executed.repair_reason == "fold-when-checking-free"


def test_illegal_range_resamples_legal_intersection_without_mutating_raw() -> None:
    raw_sample = sample_token(
        "RANGE_1_TO_1.5",
        pot_chips=150,
        session_seed=13,
        hand_number=1,
        physical_seat=4,
        decision_index=0,
    )
    raw, executed = resolve(
        "RANGE_1_TO_1.5",
        legal(minimum=200, maximum=220),
        raw_sample,
    )
    assert raw.raw_sample is raw_sample
    assert not raw.raw_legal
    assert executed.repair_reason == "resampled-legal-intersection"
    assert executed.legal_intersection_sample is not None
    assert 200 <= executed.contribution <= 220
    assert raw_sample.sampled_amount < 200  # type: ignore[operator]


def test_closed_aggression_falls_back_to_call() -> None:
    sample = sample_token(
        "RANGE_0.5_TO_0.75",
        pot_chips=150,
        session_seed=1,
        hand_number=1,
        physical_seat=4,
        decision_index=0,
    )
    raw, executed = resolve(
        "RANGE_0.5_TO_0.75",
        legal(
            actions=(ActionType.FOLD, ActionType.CALL),
            minimum=None,
            maximum=None,
        ),
        sample,
    )
    assert not raw.raw_legal
    assert executed.operation is ActionType.CALL
    assert executed.committed_hero_token == "ACTION_PASSIVE"


def test_all_in_call_is_committed_as_passive() -> None:
    raw, executed = resolve(
        "ACTION_ALL_IN",
        legal(to_call=75, actions=(ActionType.FOLD, ActionType.CALL), stack=75),
    )
    assert raw.raw_legal
    assert executed.operation is ActionType.CALL
    assert executed.contribution == 75
    assert executed.committed_hero_token == "ACTION_PASSIVE"


def test_all_in_under_raise_uses_engine_bounds() -> None:
    raw, executed = resolve(
        "ACTION_ALL_IN",
        legal(minimum=150, maximum=150, stack=150),
    )
    assert raw.raw_legal
    assert executed.operation is ActionType.RAISE
    assert executed.contribution == 150
    assert executed.committed_hero_token == "ACTION_ALL_IN"
