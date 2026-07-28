from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .positions import validate_seat


@dataclass(frozen=True)
class EngineConfig:
    """The fixed Pluribus six-max cash-game contract in integer chips."""

    player_count: int = 6
    chips_per_bb: int = 100
    small_blind: int = 50
    big_blind: int = 100
    starting_stack: int = 10_000
    min_bet: int = 100

    def __post_init__(self) -> None:
        if self.player_count != 6:
            raise ValueError("the first play-harness release requires exactly six seats")
        if self.chips_per_bb != 100:
            raise ValueError("the v0.8.1 play contract requires 100 chips per BB")
        if (self.small_blind, self.big_blind) != (50, 100):
            raise ValueError("the v0.8.1 play contract requires 0.5/1-BB blinds")
        if self.starting_stack != 10_000:
            raise ValueError("the v0.8.1 play contract requires 100-BB stacks")
        if self.min_bet != self.big_blind:
            raise ValueError("the minimum bet must equal the big blind")


@dataclass(frozen=True)
class SessionConfig:
    """Configuration that remains stable across independent hands."""

    random_seed: int = 1337
    initial_button_seat: int = 1
    fixed_button: bool = False
    engine: EngineConfig = EngineConfig()

    def __post_init__(self) -> None:
        validate_seat(self.initial_button_seat)
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise TypeError("random_seed must be an integer")

    def hand_seed(self, hand_number: int) -> int:
        """Derive a stable hand-local seed without sharing mutable RNG state."""

        if hand_number < 1:
            raise ValueError("hand_number must be positive")
        material = f"pokergpt-play:{self.random_seed}:hand:{hand_number}".encode()
        return int.from_bytes(sha256(material).digest()[:8], "big")
