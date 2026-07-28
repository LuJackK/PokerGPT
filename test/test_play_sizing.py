from __future__ import annotations

from decimal import Decimal

from poker_play.sizing import interval_for_token, sample_interval, sample_token


def test_samples_obey_open_lower_closed_upper_interval() -> None:
    for token in (
        "RANGE_0_TO_0.25",
        "RANGE_0.25_TO_0.5",
        "RANGE_1_TO_1.5",
        "RANGE_10_TO_20",
    ):
        sample = sample_token(
            token,
            pot_chips=137,
            session_seed=11,
            hand_number=2,
            physical_seat=4,
            decision_index=3,
        )
        assert sample.sampled_amount is not None
        ratio = Decimal(sample.sampled_amount) / Decimal(137)
        assert ratio > sample.interval.lower_ratio
        assert ratio <= sample.interval.upper_ratio


def test_seed_material_reproduces_raw_and_intersection_samples() -> None:
    interval = interval_for_token("RANGE_0.5_TO_0.75", 1_000)
    kwargs = dict(
        pot_chips=1_000,
        session_seed=2027,
        hand_number=9,
        physical_seat=6,
        decision_index=1,
    )
    assert sample_interval(interval, **kwargs) == sample_interval(interval, **kwargs)
    repaired = sample_interval(
        interval,
        **kwargs,
        suffix="legal-intersection",
        first_chip=620,
        last_chip=700,
    )
    repeated = sample_interval(
        interval,
        **kwargs,
        suffix="legal-intersection",
        first_chip=620,
        last_chip=700,
    )
    assert repaired == repeated
    assert repaired.seed != sample_interval(interval, **kwargs).seed
    assert 620 <= repaired.sampled_amount <= 700  # type: ignore[operator]


def test_empty_integer_interval_is_preserved() -> None:
    interval = interval_for_token("RANGE_0_TO_0.25", 1)
    sample = sample_interval(
        interval,
        pot_chips=1,
        session_seed=1,
        hand_number=1,
        physical_seat=1,
        decision_index=0,
    )
    assert interval.is_empty
    assert sample.sampled_amount is None
    assert sample.to_dict()["empty"] is True
