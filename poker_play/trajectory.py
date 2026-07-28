from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, TYPE_CHECKING

from poker_pipeline.tokenizer import PokerTokenizer

from .engine import ActionType
from .events import BOARD_REVEALED, PLAYER_ACTED, HandEvent

if TYPE_CHECKING:
    from .engine import HoldemEngine


class ContextOverflowError(RuntimeError):
    pass


@dataclass(frozen=True)
class PreparedPrefix:
    seat: int
    decision_index: int
    observation_tokens: tuple[str, ...]
    tokens: tuple[str, ...]
    ids: tuple[int, ...]


class LiveTrajectory:
    """One private v0.8.1 causal trajectory for a model-controlled seat."""

    def __init__(
        self,
        *,
        hero_seat: int,
        position: str,
        hero_cards: tuple[str, str],
        meta: Mapping[str, Any],
    ) -> None:
        if len(hero_cards) != 2:
            raise ValueError("a live trajectory requires exactly two hero cards")
        self.hero_seat = hero_seat
        self.position = position
        self.hero_cards = hero_cards
        self.meta = meta
        self.block_size = int(meta["block_size"])
        self._tokenizer = PokerTokenizer()
        if self._tokenizer.itos != list(meta["itos"]):
            raise ValueError("runtime metadata vocabulary differs from v0.8.1 tokenizer")
        position_token = f"POSITION_{position}"
        if position_token not in set(meta["position_tokens"]):
            raise ValueError(f"unsupported hero position: {position}")
        self._tokens: list[str] = ["<BOS>", position_token]
        self._ids: list[int] = [self._id(token) for token in self._tokens]
        self._decision_count = 0
        self._pending: PreparedPrefix | None = None

    @property
    def tokens(self) -> tuple[str, ...]:
        return tuple(self._tokens)

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(self._ids)

    @property
    def decision_count(self) -> int:
        return self._decision_count

    def relative_player_token(self, physical_seat: int) -> str:
        return f"PLAYER_{(physical_seat - self.hero_seat) % 6 + 1}"

    def prepare_decision(self, engine: HoldemEngine) -> PreparedPrefix:
        if engine.actor_seat != self.hero_seat:
            raise ValueError("trajectory hero is not the current engine actor")
        if self._pending is not None:
            raise RuntimeError("a decision prefix is already pending")
        legal = engine.legal_actions()
        pot = engine.pot
        if pot <= 0:
            raise ValueError("a live decision requires a positive pot")
        observation = [
            "<PLAYER_1_DECISION>",
            "PLAYER_1_HOLE_CARDS",
            *(f"CARD_{card}" for card in self.hero_cards),
        ]
        if engine.board:
            observation += [
                "CURRENT_BOARD",
                f"COUNT_{len(engine.board)}",
                *(f"CARD_{card}" for card in engine.board),
            ]
        observation += [
            "POT_SIZE_BB",
            self._range(Decimal(pot) / Decimal(engine.config.big_blind)),
            "TO_CALL_BB",
            self._range(
                Decimal(legal.to_call) / Decimal(engine.config.big_blind)
            ),
        ]
        snapshot = engine.snapshot()
        for seat_state in snapshot["seats"]:
            if not bool(seat_state["active"]):
                continue
            player = self.relative_player_token(int(seat_state["seat"]))
            if bool(seat_state["all_in"]):
                observation += [player, "STATUS_ALL_IN"]
            else:
                observation += [
                    player,
                    "STATUS_ACTIVE",
                    "STACK_POT",
                    self._range(
                        Decimal(int(seat_state["stack"])) / Decimal(pot)
                    ),
                ]
        tokens = tuple((*self._tokens, *observation))
        if len(tokens) > self.block_size:
            raise ContextOverflowError(
                f"complete decision prefix has {len(tokens)} tokens; "
                f"v0.8.1 block_size is {self.block_size}"
            )
        prepared = PreparedPrefix(
            self.hero_seat,
            self._decision_count,
            tuple(observation),
            tokens,
            tuple(self._id(token) for token in tokens),
        )
        self._pending = prepared
        return prepared

    def commit_hero_action(self, executed_token: str) -> None:
        pending = self._pending
        if pending is None:
            raise RuntimeError("no pending hero decision to commit")
        if executed_token not in set(self.meta["decision_tokens"]):
            raise ValueError(f"invalid executed hero token: {executed_token}")
        committed = (*pending.observation_tokens, executed_token)
        self._append(committed)
        self._decision_count += 1
        self._pending = None

    def discard_pending(self) -> None:
        self._pending = None

    def commit_public_action(self, event: HandEvent) -> None:
        if event.kind != PLAYER_ACTED:
            raise ValueError("expected a PLAYER_ACTED event")
        seat = int(event.payload["seat"])
        if seat == self.hero_seat:
            raise ValueError("hero actions must be committed as decision targets")
        action = str(event.payload["action"])
        tokens = [self.relative_player_token(seat), f"ACTION_{action}"]
        contribution = int(event.payload.get("contribution") or 0)
        if contribution > 0:
            pot_before = int(event.payload["pot_before_action"])
            tokens += [
                "AMOUNT_BB",
                self._range(
                    Decimal(contribution) / Decimal(event.payload["big_blind"])
                ),
                "AMOUNT_POT",
                self._range(
                    Decimal(contribution) / Decimal(max(pot_before, 100))
                ),
            ]
        self._append(tokens)

    def commit_board_reveal(self, event: HandEvent) -> None:
        if event.kind != BOARD_REVEALED:
            raise ValueError("expected a BOARD_REVEALED event")
        cards = tuple(str(card) for card in event.payload["cards"])
        self._append(
            ["BOARD_REVEAL", f"COUNT_{len(cards)}", *(f"CARD_{c}" for c in cards)]
        )

    def _append(self, tokens: list[str] | tuple[str, ...]) -> None:
        self._tokens.extend(tokens)
        self._ids.extend(self._id(token) for token in tokens)

    def _id(self, token: str) -> int:
        try:
            return int(self.meta["stoi"][token])
        except KeyError as exc:
            raise ValueError(f"token is outside runtime metadata: {token}") from exc

    @staticmethod
    def _range(value: Decimal) -> str:
        from poker_pipeline.tokenizer import range_label

        return f"RANGE_{range_label(value)}"


def executed_hero_token(event: HandEvent) -> str:
    if event.kind != PLAYER_ACTED:
        raise ValueError("expected a PLAYER_ACTED event")
    action = ActionType(str(event.payload["action"]))
    if action is ActionType.FOLD:
        return "ACTION_FOLD"
    if action in (ActionType.CHECK, ActionType.CALL):
        return "ACTION_PASSIVE"
    contribution = int(event.payload["contribution"])
    if contribution == int(event.payload["actor_stack_before_action"]):
        return "ACTION_ALL_IN"
    pot_before = int(event.payload["pot_before_action"])
    from poker_pipeline.tokenizer import range_label

    return (
        "RANGE_"
        + range_label(Decimal(contribution) / Decimal(max(pot_before, 100)))
    )
