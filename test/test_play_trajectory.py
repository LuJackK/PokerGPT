from __future__ import annotations

import pytest
from decimal import Decimal
import json
import os
from pathlib import Path
from types import SimpleNamespace

from poker_play.engine import ActionCommand, ActionType, HoldemEngine
from poker_play.model_runtime import read_validated_meta
from poker_play.trajectory import ContextOverflowError, LiveTrajectory
from poker_play.trajectory_manager import TrajectoryManager
from poker_pipeline.phh import (
    BoardReveal,
    Decision,
    ForcedPost,
    HeroTrajectory,
    HistoryAction,
    build_hero_trajectories,
    iter_archive_hand_decisions,
)
from poker_pipeline.tokenizer import PokerTokenizer
from poker_play.events import BOARD_REVEALED, PLAYER_ACTED, HandEvent


def test_initial_and_decision_prefix_follow_v081_contract() -> None:
    meta = read_validated_meta()
    engine = HoldemEngine(button_seat=1, seed=7)
    actor = engine.actor_seat
    assert actor == 4
    manager = TrajectoryManager(engine, bot_seats=[actor], meta=meta)
    trajectory = manager.trajectory_for(actor)
    assert trajectory.tokens == ("<BOS>", "POSITION_UTG")

    prefix = manager.prepare(actor, engine)
    assert prefix.tokens[:2] == ("<BOS>", "POSITION_UTG")
    assert prefix.observation_tokens[:2] == (
        "<PLAYER_1_DECISION>",
        "PLAYER_1_HOLE_CARDS",
    )
    assert tuple(meta["itos"][index] for index in prefix.ids) == prefix.tokens
    own_cards = {f"CARD_{card}" for card in engine.hole_cards_for(actor)}
    opponent_cards = {
        f"CARD_{card}"
        for seat in range(1, 7)
        if seat != actor
        for card in engine.hole_cards_for(seat)
    }
    assert own_cards.issubset(prefix.tokens)
    assert opponent_cards.isdisjoint(prefix.tokens)
    assert "POT_SIZE_BB" in prefix.tokens
    assert "TO_CALL_BB" in prefix.tokens


def test_actor_commits_target_while_other_bot_commits_public_action() -> None:
    meta = read_validated_meta()
    engine = HoldemEngine(button_seat=1, seed=7)
    actor = engine.actor_seat
    assert actor is not None
    other = 5
    manager = TrajectoryManager(engine, bot_seats=[actor, other], meta=meta)
    manager.prepare(actor, engine)
    event = engine.apply_action(ActionCommand(actor, ActionType.CALL))
    manager.commit_after_action(
        engine, actor_seat=actor, actor_hero_token="ACTION_PASSIVE"
    )

    actor_tokens = manager.trajectory_for(actor).tokens
    other_tokens = manager.trajectory_for(other).tokens
    assert actor_tokens[-1] == "ACTION_PASSIVE"
    assert f"PLAYER_{(actor - other) % 6 + 1}" in other_tokens
    assert "ACTION_CALL" in other_tokens
    assert "AMOUNT_POT" in other_tokens
    assert event.payload["pot_before_action"] == 150


def test_context_overflow_is_rejected_without_truncation() -> None:
    meta = dict(read_validated_meta())
    meta["block_size"] = 3
    engine = HoldemEngine(button_seat=1, seed=2)
    actor = engine.actor_seat
    assert actor is not None
    trajectory = LiveTrajectory(
        hero_seat=actor,
        position=engine.positions.position_for(actor),
        hero_cards=engine.hole_cards_for(actor),
        meta=meta,
    )
    with pytest.raises(ContextOverflowError):
        trajectory.prepare_decision(engine)
    assert trajectory.tokens == ("<BOS>", "POSITION_UTG")


def test_live_first_decision_matches_frozen_tokenizer_exactly() -> None:
    meta = read_validated_meta()
    engine = HoldemEngine(button_seat=1, seed=23)
    actor = engine.actor_seat
    assert actor == 4
    trajectory = LiveTrajectory(
        hero_seat=actor,
        position=engine.positions.position_for(actor),
        hero_cards=engine.hole_cards_for(actor),
        meta=meta,
    )
    trajectory.prepare_decision(engine)
    trajectory.commit_hero_action("ACTION_PASSIVE")

    snapshot = engine.snapshot()
    stacks = tuple(Decimal(item["stack"]) for item in snapshot["seats"])
    statuses = tuple(
        "ALL_IN" if item["all_in"] else "ACTIVE"
        for item in snapshot["seats"]
    )
    legal = engine.legal_actions()
    decision = Decision(
        member="synthetic",
        hand_key="synthetic",
        actor=actor - 1,
        street="PREFLOP",
        player_count=6,
        active_players=6,
        hero_cards=engine.hole_cards_for(actor),
        board=(),
        pot=Decimal(engine.pot),
        to_call=Decimal(legal.to_call),
        current_bet=Decimal(legal.current_bet),
        minimum_bet=Decimal(100),
        minimum_raise_increment=Decimal(100),
        raise_reopened=True,
        big_blind=Decimal(100),
        starting_stacks=(Decimal(10_000),) * 6,
        hero_stack=Decimal(engine.stack_for(actor)),
        effective_stack=Decimal(engine.stack_for(actor)),
        player_stacks=stacks,
        player_statuses=statuses,
        legal_actions=tuple(action.value for action in legal.actions),
        events=(),
        target_action="CALL",
        target_amount=Decimal(legal.to_call),
        target_amount_bb=Decimal(legal.to_call) / Decimal(100),
        target_amount_pot=Decimal(legal.to_call) / Decimal(engine.pot),
    )
    reference = HeroTrajectory(
        member="synthetic",
        hand_key="synthetic",
        hero=actor - 1,
        player_count=6,
        hero_cards=engine.hole_cards_for(actor),
        items=(
            ForcedPost(1, "POST_BLIND", Decimal(50), Decimal("0.5")),
            ForcedPost(2, "POST_BLIND", Decimal(100), Decimal(1)),
            decision,
        ),
    )
    encoded = PokerTokenizer().encode_trajectory(reference)
    assert trajectory.tokens == encoded.tokens[:-1]
    assert trajectory.ids == encoded.ids[:-1]


@pytest.mark.skipif(
    os.environ.get("POKERGPT_ARCHIVE_EQUIVALENCE") != "1",
    reason="bounded train/validation archive equivalence is opt-in",
)
def test_bounded_train_val_members_match_live_encoder_without_extraction() -> None:
    root = Path(__file__).resolve().parent.parent
    rows = [
        json.loads(line)
        for line in (root / "data/selected_nt_6max_v0.8.1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    selected = [
        next(row for row in rows if row["split"] == split)
        for split in ("train", "val")
    ]
    meta = read_validated_meta()
    tokenizer = PokerTokenizer()
    streamed = iter_archive_hand_decisions(
        root / "poker-hand-histories.zip", selected
    )
    for selection, decisions, error in streamed:
        assert selection["split"] in {"train", "val"}
        assert error is None
        assert decisions is not None
        for reference in build_hero_trajectories(decisions):
            encoded = tokenizer.encode_trajectory(reference)
            live = LiveTrajectory(
                hero_seat=reference.hero + 1,
                position=encoded.tokens[1].removeprefix("POSITION_"),
                hero_cards=reference.hero_cards,  # type: ignore[arg-type]
                meta=meta,
            )
            sequence = 0
            for item in reference.items:
                if isinstance(item, ForcedPost):
                    continue
                sequence += 1
                if isinstance(item, BoardReveal):
                    live.commit_board_reveal(
                        HandEvent(
                            sequence,
                            1,
                            BOARD_REVEALED,
                            {"cards": list(item.cards)},
                        )
                    )
                elif isinstance(item, HistoryAction):
                    denominator = (
                        Decimal(100)
                        if item.amount <= 0
                        else item.amount / item.amount_pot
                    )
                    live.commit_public_action(
                        HandEvent(
                            sequence,
                            1,
                            PLAYER_ACTED,
                            {
                                "seat": item.player + 1,
                                "action": item.action,
                                "contribution": int(item.amount),
                                "pot_before_action": int(denominator),
                                "big_blind": 100,
                            },
                        )
                    )
                else:
                    assert isinstance(item, Decision)
                    fake = _DecisionEngine(item)
                    live.prepare_decision(fake)
                    live.commit_hero_action(tokenizer.hero_decision_token(item))
            assert live.tokens == encoded.tokens[:-1]
            assert live.ids == encoded.ids[:-1]


class _DecisionEngine:
    def __init__(self, decision: Decision) -> None:
        self.actor_seat = decision.actor + 1
        self.board = decision.board
        self.pot = int(decision.pot)
        self.config = SimpleNamespace(big_blind=int(decision.big_blind))
        self._decision = decision

    def legal_actions(self):
        return SimpleNamespace(
            to_call=int(self._decision.to_call),
            current_bet=int(self._decision.current_bet),
        )

    def snapshot(self):
        seats = []
        for index, (stack, status) in enumerate(
            zip(
                self._decision.player_stacks,
                self._decision.player_statuses,
            ),
            start=1,
        ):
            seats.append(
                {
                    "seat": index,
                    "stack": int(stack),
                    "active": status != "FOLDED",
                    "all_in": status == "ALL_IN",
                }
            )
        return {"seats": seats}
