from __future__ import annotations

from threading import RLock
from typing import Any

from .config import SessionConfig
from .engine import ActionCommand, EngineError, HoldemEngine
from .positions import clockwise_seat


class SessionStateError(EngineError):
    pass


class StaleCommandError(EngineError):
    pass


class PokerSession:
    """Serialized multi-hand state with independent 100-BB hand resets."""

    def __init__(self, config: SessionConfig | None = None) -> None:
        self.config = config or SessionConfig()
        self._lock = RLock()
        self._hand_number = 0
        self._button_seat = self.config.initial_button_seat
        self._engine: HoldemEngine | None = None

    @property
    def engine(self) -> HoldemEngine:
        if self._engine is None:
            raise SessionStateError("no hand has been started")
        return self._engine

    def start_hand(self) -> HoldemEngine:
        with self._lock:
            if self._engine is not None and not self._engine.is_complete:
                raise SessionStateError("cannot start a new hand while one is active")
            if self._hand_number:
                if not self.config.fixed_button:
                    self._button_seat = clockwise_seat(self._button_seat)
            self._hand_number += 1
            self._engine = HoldemEngine(
                button_seat=self._button_seat,
                hand_number=self._hand_number,
                seed=self.config.hand_seed(self._hand_number),
                config=self.config.engine,
            )
            return self._engine

    def apply_action(
        self,
        command: ActionCommand,
        *,
        expected_event_sequence: int | None = None,
    ) -> None:
        with self._lock:
            engine = self.engine
            if (
                expected_event_sequence is not None
                and expected_event_sequence != len(engine.events)
            ):
                raise StaleCommandError(
                    f"stale command at event {expected_event_sequence}; "
                    f"current event is {len(engine.events)}"
                )
            engine.apply_action(command)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._engine is None:
                return {
                    "status": "READY",
                    "hand_number": 0,
                    "button_seat": self._button_seat,
                }
            return self._engine.snapshot()
