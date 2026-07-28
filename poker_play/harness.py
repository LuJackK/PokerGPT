from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Literal, Sequence

from .config import SessionConfig
from .controllers import (
    ControllerTelemetry,
    PokerGPTController,
    PredictionRuntime,
)
from .engine import ActionCommand, ActionType, HandCompleteError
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
from .session import PokerSession
from .trajectory_manager import TrajectoryManager


ControllerKind = Literal["HUMAN", "BOT"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class SetupOptions:
    human_count: int = 1
    seat_controllers: Sequence[ControllerKind] | None = None
    random_seed: int = 1337
    initial_button_seat: int = 1
    fixed_button: bool = False
    show_all_cards: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.human_count, bool) or not 0 <= self.human_count <= 6:
            raise ValueError("human_count must be between zero and six")
        if (
            isinstance(self.initial_button_seat, bool)
            or self.initial_button_seat not in range(1, 7)
        ):
            raise ValueError("initial_button_seat must be between one and six")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise TypeError("random_seed must be an integer")
        if self.seat_controllers is not None:
            if len(self.seat_controllers) != 6:
                raise ValueError("seat_controllers must contain exactly six entries")
            if any(
                controller not in ("HUMAN", "BOT")
                for controller in self.seat_controllers
            ):
                raise ValueError("every controller must be HUMAN or BOT")


class PlayHarness:
    """Framework-free application state around the authoritative poker engine."""

    def __init__(
        self,
        runtime: PredictionRuntime | None = None,
        *,
        progress_callback: Callable[[int], None] | None = None,
    ) -> None:
        self._lock = RLock()
        self._session: PokerSession | None = None
        self._controllers: dict[int, ControllerKind] = {
            seat: ("HUMAN" if seat == 1 else "BOT") for seat in range(1, 7)
        }
        self._revealed_seat: int | None = None
        self._runtime = runtime
        self._automatic_controller = (
            None if runtime is None else PokerGPTController(runtime)
        )
        self._trajectories: TrajectoryManager | None = None
        self._bot_decisions: list[ControllerTelemetry] = []
        self._last_setup = SetupOptions()
        self._progress_callback = progress_callback

    def set_progress_callback(
        self, callback: Callable[[int], None] | None
    ) -> None:
        self._progress_callback = callback

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._session = None
            self._revealed_seat = None
            self._trajectories = None
            self._bot_decisions.clear()
            return self.snapshot()

    def setup(
        self, options: SetupOptions, *, run_automatic: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            controllers = options.seat_controllers
            if controllers is None:
                controllers = tuple(
                    "HUMAN" if seat <= options.human_count else "BOT"
                    for seat in range(1, 7)
                )
            self._controllers = {
                seat: controller
                for seat, controller in enumerate(controllers, start=1)
            }
            self._last_setup = SetupOptions(
                human_count=sum(
                    controller == "HUMAN" for controller in controllers
                ),
                seat_controllers=tuple(controllers),
                random_seed=options.random_seed,
                initial_button_seat=options.initial_button_seat,
                fixed_button=options.fixed_button,
                show_all_cards=options.show_all_cards,
            )
            self._session = PokerSession(
                SessionConfig(
                    random_seed=options.random_seed,
                    initial_button_seat=options.initial_button_seat,
                    fixed_button=options.fixed_button,
                )
            )
            self._revealed_seat = None
            self._bot_decisions.clear()
            engine = self._session.start_hand()
            self._start_trajectories(engine)
            if run_automatic:
                self._run_bots()
            return self.snapshot()

    def next_hand(self, *, run_automatic: bool = True) -> dict[str, Any]:
        with self._lock:
            session = self._require_session()
            engine = session.start_hand()
            self._revealed_seat = None
            self._bot_decisions.clear()
            self._start_trajectories(engine)
            if run_automatic:
                self._run_bots()
            return self.snapshot()

    def reveal(self, *, seat: int, expected_event_sequence: int) -> dict[str, Any]:
        with self._lock:
            session = self._require_session()
            engine = session.engine
            self._assert_sequence(expected_event_sequence)
            if engine.is_complete:
                raise HandCompleteError("the hand is complete")
            if engine.actor_seat != seat:
                raise ValueError(f"seat {seat} is not the current actor")
            if self._controllers[seat] != "HUMAN":
                raise ValueError("only a human-controlled seat can be revealed")
            self._revealed_seat = seat
            return self.snapshot()

    def act(
        self,
        *,
        seat: int,
        action: ActionType | str,
        contribution_bb: str | None = None,
        expected_event_sequence: int,
        run_automatic: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._require_session()
            engine = session.engine
            self._assert_sequence(expected_event_sequence)
            if engine.actor_seat != seat:
                raise ValueError(f"seat {seat} is not the current actor")
            if self._controllers[seat] != "HUMAN":
                raise ValueError("human commands cannot control a bot seat")
            if not self._last_setup.show_all_cards and self._revealed_seat != seat:
                raise ValueError("confirm pass-and-play control before acting")
            contribution = bb_to_chips(contribution_bb)
            actor_seat = seat
            session.apply_action(
                ActionCommand(
                    seat=seat,
                    action=action,
                    contribution=contribution,
                ),
                expected_event_sequence=expected_event_sequence,
            )
            if self._trajectories is not None:
                self._trajectories.commit_after_action(
                    engine, actor_seat=actor_seat, actor_hero_token=None
                )
            self._revealed_seat = None
            if run_automatic:
                self._run_bots()
            return self.snapshot()

    def advance_bot_once(self) -> dict[str, Any]:
        """Advance exactly one automatic seat for animated desktop play."""
        with self._lock:
            engine = self._require_session().engine
            if engine.is_complete or engine.actor_seat is None:
                return self.snapshot()
            seat = engine.actor_seat
            if self._controllers[seat] != "BOT":
                return self.snapshot()
            if self._automatic_controller is None or self._trajectories is None:
                raise RuntimeError("PokerGPT automatic controller is not initialized")
            if self._progress_callback is not None:
                self._progress_callback(seat)
            self._bot_decisions.append(
                self._automatic_controller.advance_one(
                    engine=engine,
                    trajectories=self._trajectories,
                    session_seed=self._last_setup.random_seed,
                )
            )
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                return {
                    "status": "READY",
                    "hand_number": 0,
                    "button_seat": self._last_setup.initial_button_seat,
                    "controllers": self._controller_list(),
                    "setup": self._setup_dict(),
                    "checkpoint": checkpoint_status(self._runtime),
                }

            engine = self._session.engine
            base = engine.snapshot()
            folded_seats = {
                int(event.payload["seat"])
                for event in engine.events
                if event.kind == PLAYER_ACTED
                and event.payload.get("action") == ActionType.FOLD.value
            }
            showdown = engine.is_complete and len(engine.board) == 5
            legal = None
            handoff_required = False
            if not engine.is_complete and engine.actor_seat is not None:
                actor = engine.actor_seat
                if self._controllers[actor] == "HUMAN":
                    handoff_required = (
                        not self._last_setup.show_all_cards
                        and self._revealed_seat != actor
                    )
                    if not handoff_required:
                        legal = legal_actions_dict(engine.legal_actions())

            seats: list[dict[str, Any]] = []
            for seat_state in base["seats"]:
                seat = int(seat_state["seat"])
                may_see_cards = (
                    self._last_setup.show_all_cards
                    or self._revealed_seat == seat
                    or (showdown and seat not in folded_seats)
                )
                state = dict(seat_state)
                state.update(
                    {
                        "controller": self._controllers[seat],
                        "private_cards": (
                            list(engine.hole_cards_for(seat)) if may_see_cards else None
                        ),
                        "folded": seat in folded_seats,
                    }
                )
                seats.append(state)

            base.update(
                {
                    "seats": seats,
                    "controllers": self._controller_list(),
                    "setup": self._setup_dict(),
                    "checkpoint": checkpoint_status(self._runtime),
                    "handoff_required": handoff_required,
                    "revealed_seat": self._revealed_seat,
                    "legal": legal,
                    "feed": public_feed(engine.events),
                    "bot_telemetry": [
                        decision.to_dict() for decision in self._bot_decisions[-12:]
                    ],
                    "awards": awards(engine.events),
                    "showdown": showdown,
                    "can_start_next_hand": engine.is_complete,
                }
            )
            return base

    def public_transcript(self) -> dict[str, Any]:
        with self._lock:
            session = self._require_session()
            engine = session.engine
            folded = {
                int(event.payload["seat"])
                for event in engine.events
                if event.kind == PLAYER_ACTED
                and event.payload.get("action") == ActionType.FOLD.value
            }
            showdown_cards = {}
            if engine.is_complete and len(engine.board) == 5:
                showdown_cards = {
                    str(seat): list(engine.hole_cards_for(seat))
                    for seat in range(1, 7)
                    if seat not in folded
                }
            return {
                "format": "pokergpt-play-model-transcript-v2",
                "hand_number": engine.hand_number,
                "button_seat": engine.positions.button_seat,
                "session_seed": self._last_setup.random_seed,
                "model": checkpoint_status(self._runtime),
                "events": [
                    event.to_dict()
                    for event in engine.events
                    if event.kind != PRIVATE_CARDS_DEALT
                ],
                "showdown_cards": showdown_cards,
                "bot_telemetry": [
                    decision.to_dict() for decision in self._bot_decisions
                ],
            }

    def _run_bots(self) -> None:
        engine = self._require_session().engine
        while not engine.is_complete and engine.actor_seat is not None:
            seat = engine.actor_seat
            if self._controllers[seat] == "HUMAN":
                break
            if self._automatic_controller is None or self._trajectories is None:
                raise RuntimeError("PokerGPT automatic controller is not initialized")
            if self._progress_callback is not None:
                self._progress_callback(seat)
            self._bot_decisions.append(
                self._automatic_controller.advance_one(
                    engine=engine,
                    trajectories=self._trajectories,
                    session_seed=self._last_setup.random_seed,
                )
            )

    def _start_trajectories(self, engine: Any) -> None:
        bot_seats = [
            seat for seat, kind in self._controllers.items() if kind == "BOT"
        ]
        if not bot_seats:
            self._trajectories = None
            return
        if self._runtime is None:
            from .model_runtime import ModelRuntime

            self._runtime = ModelRuntime.shared()
            self._automatic_controller = PokerGPTController(self._runtime)
        self._trajectories = TrajectoryManager(
            engine, bot_seats=bot_seats, meta=self._runtime.meta
        )

    def _assert_sequence(self, expected: int) -> None:
        current = len(self._require_session().engine.events)
        if expected != current:
            raise ValueError(
                f"stale command at event {expected}; current event is {current}"
            )

    def _require_session(self) -> PokerSession:
        if self._session is None:
            raise ValueError("configure the table before starting a hand")
        return self._session

    def _controller_list(self) -> list[dict[str, Any]]:
        return [
            {"seat": seat, "controller": self._controllers[seat]}
            for seat in range(1, 7)
        ]

    def _setup_dict(self) -> dict[str, Any]:
        return {
            "human_count": sum(
                controller == "HUMAN" for controller in self._controllers.values()
            ),
            "bot_count": sum(
                controller == "BOT" for controller in self._controllers.values()
            ),
            "random_seed": self._last_setup.random_seed,
            "initial_button_seat": self._last_setup.initial_button_seat,
            "fixed_button": self._last_setup.fixed_button,
            "show_all_cards": self._last_setup.show_all_cards,
            "decoding_mode": "ARGMAX",
        }


def bb_to_chips(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        bb = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("contribution must be a decimal number of BB") from exc
    chips = bb * 100
    if not bb.is_finite() or chips != chips.to_integral_value() or chips <= 0:
        raise ValueError("contribution must be a positive amount in 0.01-BB chips")
    return int(chips)


def chips_to_bb(chips: int | None) -> str | None:
    if chips is None:
        return None
    return f"{Decimal(chips) / Decimal(100):.2f}"


def legal_actions_dict(legal: Any) -> dict[str, Any]:
    return {
        "seat": legal.seat,
        "actions": [action.value for action in legal.actions],
        "to_call": legal.to_call,
        "to_call_bb": chips_to_bb(legal.to_call),
        "minimum_aggressive_contribution": legal.minimum_aggressive_contribution,
        "maximum_aggressive_contribution": legal.maximum_aggressive_contribution,
        "minimum_aggressive_bb": chips_to_bb(
            legal.minimum_aggressive_contribution
        ),
        "maximum_aggressive_bb": chips_to_bb(
            legal.maximum_aggressive_contribution
        ),
    }


def checkpoint_status(runtime: PredictionRuntime | None = None) -> dict[str, Any]:
    if runtime is not None:
        return dict(runtime.status())
    relative = Path(
        "artifacts/checkpoints/pokergpt-pluribus-v0.8.1-seed1337-best.pt"
    )
    return {
        "label": "PokerGPT v0.8.1 · seed 1337 · best",
        "path": relative.as_posix(),
        "available": (PROJECT_ROOT / relative).exists(),
        "ready": False,
        "notice": "The validated model loads when the first bot table starts.",
    }


def awards(events: tuple[HandEvent, ...]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for event in events:
        if event.kind != POT_AWARDED:
            continue
        for seat, amount in event.payload.get("awards", {}).items():
            result.append(
                {
                    "seat": int(seat),
                    "amount": int(amount),
                    "amount_bb": chips_to_bb(int(amount)),
                    "pot_index": event.payload.get("pot_index"),
                }
            )
    return result


def public_feed(events: tuple[HandEvent, ...]) -> list[dict[str, Any]]:
    feed: list[dict[str, Any]] = []
    for event in events:
        payload = event.payload
        item: dict[str, Any] | None = None
        if event.kind == HAND_STARTED:
            item = {
                "kind": event.kind,
                "title": f"Hand {event.hand_number} started",
                "detail": f"Button at Seat {payload['button_seat']}",
            }
        elif event.kind == BOARD_REVEALED:
            item = {
                "kind": event.kind,
                "title": "Board dealt",
                "detail": " ".join(payload["cards"]),
            }
        elif event.kind == PLAYER_ACTED:
            contribution = int(payload.get("contribution") or 0)
            detail = str(payload["action"]).title()
            if contribution:
                detail += f" · {chips_to_bb(contribution)} BB"
            item = {
                "kind": event.kind,
                "title": (
                    f"Seat {payload['seat']} · "
                    f"{str(payload['position']).replace('_', ' ').title()}"
                ),
                "detail": detail,
            }
        elif event.kind == PLAYER_ALL_IN:
            item = {
                "kind": event.kind,
                "title": f"Seat {payload['seat']}",
                "detail": "All in",
            }
        elif event.kind == POT_AWARDED:
            winners = ", ".join(
                f"Seat {seat}" for seat in payload.get("awards", {})
            )
            item = {
                "kind": event.kind,
                "title": f"{winners} awarded",
                "detail": f"{chips_to_bb(int(payload['amount']))} BB",
            }
        elif event.kind == HAND_COMPLETED:
            item = {
                "kind": event.kind,
                "title": "Hand complete",
                "detail": "Stacks reset before the next hand",
            }
        if item is not None:
            item["sequence"] = event.sequence
            feed.append(item)
    return feed
