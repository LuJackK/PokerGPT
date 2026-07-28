from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


HAND_STARTED = "HAND_STARTED"
PRIVATE_CARDS_DEALT = "PRIVATE_CARDS_DEALT"
BOARD_REVEALED = "BOARD_REVEALED"
PLAYER_ACTED = "PLAYER_ACTED"
PLAYER_ALL_IN = "PLAYER_ALL_IN"
POT_AWARDED = "POT_AWARDED"
HAND_COMPLETED = "HAND_COMPLETED"


@dataclass(frozen=True)
class HandEvent:
    """One ordered, canonical transition accepted by the engine."""

    sequence: int
    hand_number: int
    kind: str
    payload: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "hand_number": self.hand_number,
            "kind": self.kind,
            "payload": dict(self.payload),
        }
