from __future__ import annotations

from typing import Any, Iterable, Mapping

from .engine import HoldemEngine
from .events import BOARD_REVEALED, PLAYER_ACTED, HandEvent
from .trajectory import LiveTrajectory, PreparedPrefix


class TrajectoryManager:
    """Routes accepted engine events into isolated bot perspectives."""

    def __init__(
        self,
        engine: HoldemEngine,
        *,
        bot_seats: Iterable[int],
        meta: Mapping[str, Any],
    ) -> None:
        self._trajectories = {
            seat: LiveTrajectory(
                hero_seat=seat,
                position=engine.positions.position_for(seat),
                hero_cards=engine.hole_cards_for(seat),
                meta=meta,
            )
            for seat in bot_seats
        }
        self._event_cursor = len(engine.events)

    @property
    def bot_seats(self) -> tuple[int, ...]:
        return tuple(sorted(self._trajectories))

    def trajectory_for(self, seat: int) -> LiveTrajectory:
        try:
            return self._trajectories[seat]
        except KeyError as exc:
            raise ValueError(f"seat {seat} has no model trajectory") from exc

    def prepare(self, seat: int, engine: HoldemEngine) -> PreparedPrefix:
        return self.trajectory_for(seat).prepare_decision(engine)

    def commit_after_action(
        self,
        engine: HoldemEngine,
        *,
        actor_seat: int,
        actor_hero_token: str | None,
    ) -> None:
        new_events = engine.events[self._event_cursor :]
        action_count = 0
        for event in new_events:
            if event.kind == PLAYER_ACTED:
                action_count += 1
                self._route_action(event, actor_seat, actor_hero_token)
            elif event.kind == BOARD_REVEALED:
                for trajectory in self._trajectories.values():
                    trajectory.commit_board_reveal(event)
        if action_count != 1:
            raise RuntimeError(
                f"expected one accepted action event, observed {action_count}"
            )
        self._event_cursor = len(engine.events)

    def _route_action(
        self,
        event: HandEvent,
        actor_seat: int,
        actor_hero_token: str | None,
    ) -> None:
        if int(event.payload["seat"]) != actor_seat:
            raise RuntimeError("accepted action event actor does not match controller")
        for seat, trajectory in self._trajectories.items():
            if seat == actor_seat:
                if actor_hero_token is None:
                    raise RuntimeError("bot actor result has no committed hero token")
                trajectory.commit_hero_action(actor_hero_token)
            else:
                trajectory.commit_public_action(event)
