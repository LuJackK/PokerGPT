from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import random
from typing import Literal


RANGE_INTERVALS: dict[str, tuple[Decimal, Decimal]] = {
    "RANGE_0_TO_0.25": (Decimal("0"), Decimal("0.25")),
    "RANGE_0.25_TO_0.5": (Decimal("0.25"), Decimal("0.5")),
    "RANGE_0.5_TO_0.75": (Decimal("0.5"), Decimal("0.75")),
    "RANGE_0.75_TO_1": (Decimal("0.75"), Decimal("1")),
    "RANGE_1_TO_1.5": (Decimal("1"), Decimal("1.5")),
    "RANGE_1.5_TO_2": (Decimal("1.5"), Decimal("2")),
    "RANGE_2_TO_3": (Decimal("2"), Decimal("3")),
    "RANGE_3_TO_5": (Decimal("3"), Decimal("5")),
    "RANGE_5_TO_10": (Decimal("5"), Decimal("10")),
    "RANGE_10_TO_20": (Decimal("10"), Decimal("20")),
}


@dataclass(frozen=True)
class IntegerInterval:
    lower_ratio: Decimal
    upper_ratio: Decimal
    first_chip: int
    last_chip: int

    @property
    def is_empty(self) -> bool:
        return self.first_chip > self.last_chip


@dataclass(frozen=True)
class SizingSample:
    seed: int
    seed_suffix: str
    interval: IntegerInterval
    sampled_amount: int | None
    sampled_ratio: Decimal | None

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "seed_suffix": self.seed_suffix,
            "lower_ratio": str(self.interval.lower_ratio),
            "upper_ratio": str(self.interval.upper_ratio),
            "first_chip": self.interval.first_chip,
            "last_chip": self.interval.last_chip,
            "empty": self.interval.is_empty,
            "sampled_amount": self.sampled_amount,
            "sampled_ratio": (
                None if self.sampled_ratio is None else str(self.sampled_ratio)
            ),
        }


def interval_for_token(token: str, pot_chips: int) -> IntegerInterval:
    if token not in RANGE_INTERVALS:
        raise ValueError(f"{token!r} is not an executable sizing range")
    if isinstance(pot_chips, bool) or not isinstance(pot_chips, int) or pot_chips <= 0:
        raise ValueError("pot_chips must be a positive integer")
    lower, upper = RANGE_INTERVALS[token]
    first = int(lower * pot_chips) + 1
    last = int(upper * pot_chips)
    return IntegerInterval(lower, upper, first, last)


def derive_sizing_seed(
    session_seed: int,
    hand_number: int,
    physical_seat: int,
    decision_index: int,
    suffix: Literal["raw", "legal-intersection"],
) -> int:
    material = json.dumps(
        [session_seed, hand_number, physical_seat, decision_index, suffix],
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def sample_interval(
    interval: IntegerInterval,
    *,
    pot_chips: int,
    session_seed: int,
    hand_number: int,
    physical_seat: int,
    decision_index: int,
    suffix: Literal["raw", "legal-intersection"] = "raw",
    first_chip: int | None = None,
    last_chip: int | None = None,
) -> SizingSample:
    seed = derive_sizing_seed(
        session_seed, hand_number, physical_seat, decision_index, suffix
    )
    first = interval.first_chip if first_chip is None else first_chip
    last = interval.last_chip if last_chip is None else last_chip
    sampled = None if first > last else random.Random(seed).randint(first, last)
    ratio = None if sampled is None else Decimal(sampled) / Decimal(pot_chips)
    effective = IntegerInterval(
        interval.lower_ratio, interval.upper_ratio, first, last
    )
    return SizingSample(seed, suffix, effective, sampled, ratio)


def sample_token(
    token: str,
    *,
    pot_chips: int,
    session_seed: int,
    hand_number: int,
    physical_seat: int,
    decision_index: int,
) -> SizingSample:
    return sample_interval(
        interval_for_token(token, pot_chips),
        pot_chips=pot_chips,
        session_seed=session_seed,
        hand_number=hand_number,
        physical_seat=physical_seat,
        decision_index=decision_index,
    )
