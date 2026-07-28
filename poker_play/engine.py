from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
from typing import Any, Iterable

from pokerkit import (
    Automation,
    Card,
    ChipsPushing,
    Deck,
    Mode,
    NoLimitTexasHoldem,
)

from poker_pipeline.legality import LegalityState

from .config import EngineConfig
from .events import (
    BOARD_REVEALED,
    HAND_COMPLETED,
    HAND_STARTED,
    PLAYER_ACTED,
    PLAYER_ALL_IN,
    POT_AWARDED,
    PRIVATE_CARDS_DEALT,
    HandEvent,
)
from .positions import PositionMap, assign_positions, validate_seat


class EngineError(RuntimeError):
    """Base error for rejected play-harness engine transitions."""


class HandCompleteError(EngineError):
    pass


class OutOfTurnError(EngineError):
    pass


class InvalidActionError(EngineError):
    pass


class EngineInvariantError(EngineError):
    pass


class ActionType(str, Enum):
    FOLD = "FOLD"
    CHECK = "CHECK"
    CALL = "CALL"
    BET = "BET"
    RAISE = "RAISE"


@dataclass(frozen=True)
class ActionCommand:
    """A physical-seat command with an incremental aggressive contribution."""

    seat: int
    action: ActionType | str
    contribution: int | None = None


@dataclass(frozen=True)
class LegalActions:
    seat: int
    actions: tuple[ActionType, ...]
    to_call: int
    current_bet: int
    street_contribution: int
    remaining_stack: int
    minimum_aggressive_contribution: int | None
    maximum_aggressive_contribution: int | None

    def allows(self, action: ActionType | str) -> bool:
        try:
            normalized = ActionType(action)
        except ValueError:
            return False
        return normalized in self.actions


_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


class HoldemEngine:
    """Narrow authoritative adapter around one PokerKit Hold'em state."""

    def __init__(
        self,
        *,
        button_seat: int,
        hand_number: int = 1,
        seed: int = 0,
        config: EngineConfig | None = None,
    ) -> None:
        validate_seat(button_seat)
        if hand_number < 1:
            raise ValueError("hand_number must be positive")
        self.config = config or EngineConfig()
        self.hand_number = hand_number
        self.seed = seed
        self.positions: PositionMap = assign_positions(button_seat)
        self._events: list[HandEvent] = []
        self._completion_recorded = False
        self._dealt_hole_cards: dict[int, tuple[str, str]] = {}

        deck = list(Deck.STANDARD)
        random.Random(seed).shuffle(deck)
        self._deal_stack: list[Card] = deck

        self._state = NoLimitTexasHoldem.create_state(
            _AUTOMATIONS,
            True,
            0,
            (self.config.small_blind, self.config.big_blind),
            self.config.min_bet,
            (self.config.starting_stack,) * self.config.player_count,
            self.config.player_count,
            mode=Mode.TOURNAMENT,
        )
        self._operation_cursor = len(self._state.operations)
        self._append_event(
            HAND_STARTED,
            {
                "button_seat": button_seat,
                "positions": [
                    {
                        "seat": seat,
                        "position": self.positions.position_for(seat),
                        "engine_index": self.positions.engine_index_for(seat),
                    }
                    for seat in range(1, self.config.player_count + 1)
                ],
                "starting_stack": self.config.starting_stack,
                "small_blind": self.config.small_blind,
                "big_blind": self.config.big_blind,
                "seed": seed,
            },
        )
        self._deal_private_cards()
        self._advance_automatic_state()

    @property
    def events(self) -> tuple[HandEvent, ...]:
        return tuple(self._events)

    @property
    def status(self) -> str:
        return "ACTIVE" if self._state.status else "COMPLETE"

    @property
    def is_complete(self) -> bool:
        return not self._state.status

    @property
    def actor_seat(self) -> int | None:
        engine_index = self._state.actor_index
        if engine_index is None:
            return None
        return self.positions.seat_for_engine_index(engine_index)

    @property
    def board(self) -> tuple[str, ...]:
        return tuple(self._card_code(board[0]) for board in self._state.board_cards)

    @property
    def pot(self) -> int:
        return int(self._state.total_pot_amount)

    def hole_cards_for(self, seat: int) -> tuple[str, str]:
        validate_seat(seat)
        preserved = self._dealt_hole_cards.get(seat)
        if preserved is not None:
            return preserved
        engine_index = self.positions.engine_index_for(seat)
        cards = tuple(
            self._card_code(card) for card in self._state.hole_cards[engine_index]
        )
        if len(cards) != 2:
            raise EngineInvariantError(f"seat {seat} does not have two hole cards")
        return cards  # type: ignore[return-value]

    def stack_for(self, seat: int) -> int:
        engine_index = self.positions.engine_index_for(seat)
        return int(self._state.stacks[engine_index])

    def legal_actions(self) -> LegalActions:
        if self.is_complete:
            raise HandCompleteError("the hand is complete")
        actor_index = self._state.actor_index
        if actor_index is None:
            raise EngineInvariantError("active hand has no actor")
        seat = self.positions.seat_for_engine_index(actor_index)
        to_call = int(self._state.checking_or_calling_amount or 0)
        current_bet = max(int(value) for value in self._state.bets)
        street_contribution = int(self._state.bets[actor_index])
        actions: list[ActionType] = []
        if self._state.can_fold():
            actions.append(ActionType.FOLD)
        if self._state.can_check_or_call():
            actions.append(ActionType.CALL if to_call else ActionType.CHECK)

        minimum: int | None = None
        maximum: int | None = None
        if self._state.can_complete_bet_or_raise_to():
            aggressive = ActionType.RAISE if current_bet else ActionType.BET
            actions.append(aggressive)
            minimum_to = self._state.min_completion_betting_or_raising_to_amount
            maximum_to = self._state.max_completion_betting_or_raising_to_amount
            if minimum_to is None or maximum_to is None:
                raise EngineInvariantError("PokerKit omitted legal aggressive bounds")
            maximum = int(maximum_to) - street_contribution
            minimum = min(int(minimum_to) - street_contribution, maximum)

        return LegalActions(
            seat=seat,
            actions=tuple(actions),
            to_call=to_call,
            current_bet=current_bet,
            street_contribution=street_contribution,
            remaining_stack=int(self._state.stacks[actor_index]),
            minimum_aggressive_contribution=minimum,
            maximum_aggressive_contribution=maximum,
        )

    def legality_state(self) -> LegalityState:
        """Mirror the engine's exact public betting state for model adapters."""

        legal = self.legal_actions()
        last_full_raise = int(
            self._state.completion_betting_or_raising_amount
            or self.config.min_bet
        )
        return LegalityState(
            pot=self.pot,
            to_call=legal.to_call,
            current_bet=legal.current_bet,
            street_contribution=legal.street_contribution,
            remaining_stack=legal.remaining_stack,
            minimum_bet=self.config.min_bet,
            minimum_raise_increment=max(self.config.min_bet, last_full_raise),
            raise_reopened=ActionType.RAISE in legal.actions,
        )

    def apply_action(self, command: ActionCommand) -> HandEvent:
        if self.is_complete:
            raise HandCompleteError("the hand is complete")
        validate_seat(command.seat)
        if command.seat != self.actor_seat:
            raise OutOfTurnError(
                f"seat {command.seat} cannot act; current actor is seat {self.actor_seat}"
            )
        try:
            action = (
                command.action
                if isinstance(command.action, ActionType)
                else ActionType(str(command.action).upper())
            )
        except ValueError as exc:
            raise InvalidActionError(f"unknown action: {command.action!r}") from exc

        legal = self.legal_actions()
        if action not in legal.actions:
            available = ", ".join(item.value for item in legal.actions)
            raise InvalidActionError(
                f"{action.value} is unavailable for seat {command.seat}; "
                f"legal actions: {available}"
            )
        actor_index = self._state.actor_index
        if actor_index is None:
            raise EngineInvariantError("active hand has no actor")
        pot_before_action = self.pot
        stack_before = int(self._state.stacks[actor_index])
        raise_to: int | None = None

        if action is ActionType.FOLD:
            if command.contribution not in (None, 0):
                raise InvalidActionError("fold cannot carry a contribution")
            self._state.fold()
            executed_contribution = 0
        elif action in (ActionType.CHECK, ActionType.CALL):
            if command.contribution not in (None, 0):
                raise InvalidActionError(f"{action.value.lower()} cannot carry a contribution")
            operation = self._state.check_or_call()
            executed_contribution = int(operation.amount)
        else:
            contribution = self._validate_contribution(command.contribution)
            raise_to = legal.street_contribution + contribution
            if not self._state.can_complete_bet_or_raise_to(raise_to):
                raise InvalidActionError(
                    f"{action.value} contribution {contribution} is outside the "
                    f"legal range {legal.minimum_aggressive_contribution}.."
                    f"{legal.maximum_aggressive_contribution}"
                )
            self._state.complete_bet_or_raise_to(raise_to)
            executed_contribution = contribution

        action_event = self._append_event(
            PLAYER_ACTED,
            {
                "seat": command.seat,
                "position": self.positions.position_for(command.seat),
                "action": action.value,
                "contribution": executed_contribution,
                "raise_to": raise_to,
                "pot_before_action": pot_before_action,
                "actor_stack_before_action": stack_before,
                "big_blind": self.config.big_blind,
            },
        )
        if executed_contribution == stack_before:
            self._append_event(PLAYER_ALL_IN, {"seat": command.seat})
        self._advance_automatic_state()
        return action_event

    def snapshot(self) -> dict[str, Any]:
        street_index = self._state.street_index
        street = (
            ("PREFLOP", "FLOP", "TURN", "RIVER")[street_index]
            if street_index is not None and 0 <= street_index <= 3
            else None
        )
        return {
            "hand_number": self.hand_number,
            "status": self.status,
            "button_seat": self.positions.button_seat,
            "actor_seat": self.actor_seat,
            "street": street,
            "board": list(self.board),
            "pot": self.pot,
            "event_sequence": len(self._events),
            "seats": [
                {
                    "seat": seat,
                    "position": self.positions.position_for(seat),
                    "stack": self.stack_for(seat),
                    "bet": int(
                        self._state.bets[self.positions.engine_index_for(seat)]
                    ),
                    "active": bool(
                        self._state.statuses[self.positions.engine_index_for(seat)]
                    ),
                    "all_in": (
                        self.stack_for(seat) == 0
                        and bool(
                            self._state.statuses[
                                self.positions.engine_index_for(seat)
                            ]
                        )
                    ),
                }
                for seat in range(1, self.config.player_count + 1)
            ],
        }

    def _deal_private_cards(self) -> None:
        while self._state.can_deal_hole():
            engine_index = self._state.hole_dealee_index
            if engine_index is None:
                raise EngineInvariantError("PokerKit omitted the next hole-card recipient")
            cards = self._draw(2)
            operation = self._state.deal_hole(self._card_text(cards))
            seat = self.positions.seat_for_engine_index(operation.player_index)
            dealt_cards = tuple(
                self._card_code(card) for card in operation.cards
            )
            if len(dealt_cards) != 2:
                raise EngineInvariantError(
                    f"seat {seat} was not dealt exactly two hole cards"
                )
            self._dealt_hole_cards[seat] = dealt_cards  # type: ignore[assignment]
            self._append_event(
                PRIVATE_CARDS_DEALT,
                {
                    "seat": seat,
                    "cards": list(dealt_cards),
                },
            )

    def _advance_automatic_state(self) -> None:
        while self._state.status and self._state.actor_index is None:
            if self._state.can_burn_card():
                self._state.burn_card(self._card_code(self._draw(1)[0]))
                continue
            if self._state.can_deal_board():
                count = self._state.board_dealing_count
                if count is None:
                    raise EngineInvariantError("PokerKit omitted the board deal count")
                operation = self._state.deal_board(
                    self._card_text(self._draw(int(count)))
                )
                self._append_event(
                    BOARD_REVEALED,
                    {
                        "cards": [
                            self._card_code(card) for card in operation.cards
                        ],
                        "board": list(self.board),
                    },
                )
                continue
            raise EngineInvariantError(
                "PokerKit is active with no actor or supported chance operation"
            )
        self._capture_engine_awards()
        if not self._state.status and not self._completion_recorded:
            self._completion_recorded = True
            self._append_event(
                HAND_COMPLETED,
                {
                    "board": list(self.board),
                    "stacks": {
                        str(seat): self.stack_for(seat)
                        for seat in range(1, self.config.player_count + 1)
                    },
                },
            )

    def _capture_engine_awards(self) -> None:
        operations = self._state.operations
        for operation in operations[self._operation_cursor :]:
            if isinstance(operation, ChipsPushing):
                awards = {
                    str(self.positions.seat_for_engine_index(engine_index)): int(amount)
                    for engine_index, amount in enumerate(operation.amounts)
                    if amount
                }
                self._append_event(
                    POT_AWARDED,
                    {
                        "pot_index": operation.pot_index,
                        "amount": int(operation.total_amount),
                        "awards": awards,
                    },
                )
        self._operation_cursor = len(operations)

    def _append_event(self, kind: str, payload: dict[str, Any]) -> HandEvent:
        event = HandEvent(
            sequence=len(self._events) + 1,
            hand_number=self.hand_number,
            kind=kind,
            payload=payload,
        )
        self._events.append(event)
        return event

    def _draw(self, count: int) -> tuple[Card, ...]:
        if count < 1 or len(self._deal_stack) < count:
            raise EngineInvariantError("deterministic deck is exhausted")
        return tuple(self._deal_stack.pop() for _ in range(count))

    @staticmethod
    def _card_text(cards: Iterable[Card]) -> str:
        return "".join(HoldemEngine._card_code(card) for card in cards)

    @staticmethod
    def _card_code(card: Card) -> str:
        return repr(card)

    @staticmethod
    def _validate_contribution(contribution: int | None) -> int:
        if (
            contribution is None
            or isinstance(contribution, bool)
            or not isinstance(contribution, int)
            or contribution <= 0
        ):
            raise InvalidActionError(
                "bet and raise commands require a positive integer contribution"
            )
        return contribution
