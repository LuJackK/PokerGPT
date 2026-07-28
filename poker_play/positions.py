from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


SEATS = (1, 2, 3, 4, 5, 6)
POSITIONS = ("SMALL_BLIND", "BIG_BLIND", "UTG", "HIJACK", "CUTOFF", "BUTTON")


def validate_seat(seat: int) -> int:
    if isinstance(seat, bool) or not isinstance(seat, int) or seat not in SEATS:
        raise ValueError(f"seat must be one of {SEATS}, got {seat!r}")
    return seat


def clockwise_seat(seat: int, steps: int = 1) -> int:
    validate_seat(seat)
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    return ((seat - 1 + steps) % len(SEATS)) + 1


@dataclass(frozen=True)
class PositionMap:
    """Map stable physical seats to PokerKit's per-hand player indexes."""

    button_seat: int
    seat_to_position: Mapping[int, str]
    seat_to_engine_index: Mapping[int, int]
    engine_index_to_seat: tuple[int, ...]

    def position_for(self, seat: int) -> str:
        validate_seat(seat)
        return self.seat_to_position[seat]

    def engine_index_for(self, seat: int) -> int:
        validate_seat(seat)
        return self.seat_to_engine_index[seat]

    def seat_for_engine_index(self, engine_index: int) -> int:
        if isinstance(engine_index, bool) or not 0 <= engine_index < len(SEATS):
            raise ValueError(f"invalid engine player index: {engine_index!r}")
        return self.engine_index_to_seat[engine_index]


def assign_positions(button_seat: int) -> PositionMap:
    """Assign SB, BB, UTG, HJ, CO, BTN clockwise from a physical button."""

    validate_seat(button_seat)
    engine_order = tuple(clockwise_seat(button_seat, step) for step in range(1, 7))
    seat_to_position = {
        seat: POSITIONS[engine_index]
        for engine_index, seat in enumerate(engine_order)
    }
    seat_to_engine_index = {
        seat: engine_index for engine_index, seat in enumerate(engine_order)
    }
    return PositionMap(
        button_seat=button_seat,
        seat_to_position=MappingProxyType(seat_to_position),
        seat_to_engine_index=MappingProxyType(seat_to_engine_index),
        engine_index_to_seat=engine_order,
    )
