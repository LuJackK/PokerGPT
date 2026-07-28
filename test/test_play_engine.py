from __future__ import annotations

import unittest

from poker_play.config import SessionConfig
from poker_play.engine import (
    ActionCommand,
    ActionType,
    HoldemEngine,
    InvalidActionError,
    OutOfTurnError,
)
from poker_play.events import (
    BOARD_REVEALED,
    HAND_COMPLETED,
    PLAYER_ALL_IN,
    POT_AWARDED,
)
from poker_play.session import PokerSession, StaleCommandError


def passive_command(engine: HoldemEngine) -> ActionCommand:
    legal = engine.legal_actions()
    action = ActionType.CALL if ActionType.CALL in legal.actions else ActionType.CHECK
    return ActionCommand(legal.seat, action)


class HoldemEngineTests(unittest.TestCase):
    def test_preflop_and_postflop_action_order(self) -> None:
        engine = HoldemEngine(button_seat=1, seed=123)
        preflop_order = []
        while engine.snapshot()["street"] == "PREFLOP":
            preflop_order.append(engine.actor_seat)
            engine.apply_action(passive_command(engine))

        self.assertEqual(preflop_order, [4, 5, 6, 1, 2, 3])
        self.assertEqual(engine.snapshot()["street"], "FLOP")
        self.assertEqual(engine.actor_seat, 2)
        self.assertEqual(len(engine.board), 3)
        self.assertTrue(any(event.kind == BOARD_REVEALED for event in engine.events))

        postflop_order = []
        while engine.snapshot()["street"] == "FLOP":
            postflop_order.append(engine.actor_seat)
            engine.apply_action(passive_command(engine))
        self.assertEqual(postflop_order, [2, 3, 4, 5, 6, 1])

    def test_complete_showdown_settles_all_chips(self) -> None:
        engine = HoldemEngine(button_seat=3, seed=99)
        while not engine.is_complete:
            engine.apply_action(passive_command(engine))

        self.assertEqual(len(engine.board), 5)
        self.assertEqual(sum(engine.stack_for(seat) for seat in range(1, 7)), 60_000)
        self.assertEqual(engine.pot, 0)
        self.assertTrue(any(event.kind == POT_AWARDED for event in engine.events))
        self.assertEqual(engine.events[-1].kind, HAND_COMPLETED)

    def test_engine_rejects_out_of_turn_and_illegal_actions(self) -> None:
        engine = HoldemEngine(button_seat=1, seed=5)
        with self.assertRaises(OutOfTurnError):
            engine.apply_action(ActionCommand(seat=1, action=ActionType.CALL))

        actor = engine.actor_seat
        assert actor is not None
        with self.assertRaises(InvalidActionError):
            engine.apply_action(ActionCommand(seat=actor, action=ActionType.CHECK))
        with self.assertRaises(InvalidActionError):
            engine.apply_action(
                ActionCommand(seat=actor, action=ActionType.RAISE, contribution=1)
            )

    def test_equal_seed_reproduces_private_cards_and_board(self) -> None:
        first = HoldemEngine(button_seat=2, seed=2027)
        second = HoldemEngine(button_seat=2, seed=2027)
        self.assertEqual(
            [first.hole_cards_for(seat) for seat in range(1, 7)],
            [second.hole_cards_for(seat) for seat in range(1, 7)],
        )
        while first.snapshot()["street"] == "PREFLOP":
            first.apply_action(passive_command(first))
            second.apply_action(passive_command(second))
        self.assertEqual(first.board, second.board)

    def test_legality_state_mirrors_initial_engine_bounds(self) -> None:
        engine = HoldemEngine(button_seat=1, seed=7)
        public = engine.legal_actions()
        model = engine.legality_state()

        self.assertEqual(public.to_call, 100)
        self.assertEqual(public.minimum_aggressive_contribution, 200)
        self.assertEqual(public.maximum_aggressive_contribution, 10_000)
        self.assertEqual(model.to_call, 100)
        self.assertEqual(model.current_bet, 100)
        self.assertEqual(model.minimum_raise_increment, 100)
        self.assertTrue(model.raise_reopened)

    def test_all_in_action_records_executed_contribution_before_settlement(self) -> None:
        engine = HoldemEngine(button_seat=1, seed=71)
        actor = engine.actor_seat
        assert actor is not None
        event = engine.apply_action(
            ActionCommand(actor, ActionType.RAISE, contribution=10_000)
        )

        self.assertEqual(event.payload["contribution"], 10_000)
        self.assertEqual(event.payload["raise_to"], 10_000)
        self.assertEqual(engine.events[-1].kind, PLAYER_ALL_IN)

        while not engine.is_complete:
            next_actor = engine.actor_seat
            assert next_actor is not None
            engine.apply_action(ActionCommand(next_actor, ActionType.FOLD))
        self.assertEqual(engine.stack_for(actor), 10_150)


class PokerSessionTests(unittest.TestCase):
    def test_next_hand_resets_stacks_and_rotates_button(self) -> None:
        session = PokerSession(SessionConfig(random_seed=11, initial_button_seat=6))
        first = session.start_hand()
        while not first.is_complete:
            actor = first.actor_seat
            assert actor is not None
            first.apply_action(ActionCommand(actor, ActionType.FOLD))

        self.assertNotEqual(
            [first.stack_for(seat) for seat in range(1, 7)],
            [10_000] * 6,
        )
        second = session.start_hand()
        self.assertEqual(second.positions.button_seat, 1)
        self.assertEqual(
            [second.stack_for(seat) for seat in range(1, 7)],
            [10_000, 9_950, 9_900, 10_000, 10_000, 10_000],
        )
        self.assertTrue(
            all(
                seat["stack"] + seat["bet"] == 10_000
                for seat in second.snapshot()["seats"]
            )
        )

    def test_stale_commands_are_rejected(self) -> None:
        session = PokerSession()
        engine = session.start_hand()
        sequence = len(engine.events)
        command = passive_command(engine)
        session.apply_action(command, expected_event_sequence=sequence)

        with self.assertRaises(StaleCommandError):
            session.apply_action(
                passive_command(engine),
                expected_event_sequence=sequence,
            )


if __name__ == "__main__":
    unittest.main()
