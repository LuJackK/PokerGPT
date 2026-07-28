from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .engine import ActionCommand, ActionType, LegalActions
from .sizing import SizingSample, sample_interval


@dataclass(frozen=True)
class RawDecision:
    probabilities: tuple[tuple[str, float], ...]
    selected_token: str
    mapped_intent: str
    raw_sample: SizingSample | None
    raw_legal: bool
    diagnostic_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "probabilities": dict(self.probabilities),
            "selected_token": self.selected_token,
            "mapped_intent": self.mapped_intent,
            "raw_interval": (
                None if self.raw_sample is None else self.raw_sample.to_dict()
            ),
            "raw_legal": self.raw_legal,
            "diagnostic_reason": self.diagnostic_reason,
        }


@dataclass(frozen=True)
class ExecutedDecision:
    operation: ActionType
    contribution: int
    raise_to_amount: int | None
    committed_hero_token: str
    repair_required: bool
    repair_reason: str | None
    legal_intersection_sample: SizingSample | None = None
    outside_predicted_interval: bool = False

    @property
    def command_contribution(self) -> int | None:
        if self.operation in (ActionType.BET, ActionType.RAISE):
            return self.contribution
        return None

    def command(self, seat: int) -> ActionCommand:
        return ActionCommand(seat, self.operation, self.command_contribution)

    def to_dict(self) -> dict[str, object]:
        return {
            "operation": self.operation.value,
            "contribution": self.contribution,
            "raise_to_amount": self.raise_to_amount,
            "committed_hero_token": self.committed_hero_token,
            "repair_required": self.repair_required,
            "repair_reason": self.repair_reason,
            "outside_predicted_interval": self.outside_predicted_interval,
            "legal_intersection_sample": (
                None
                if self.legal_intersection_sample is None
                else self.legal_intersection_sample.to_dict()
            ),
        }


def _passive(legal: LegalActions) -> ActionType:
    return ActionType.CALL if legal.to_call else ActionType.CHECK


def _aggressive_action(legal: LegalActions) -> ActionType | None:
    if ActionType.RAISE in legal.actions:
        return ActionType.RAISE
    if ActionType.BET in legal.actions:
        return ActionType.BET
    return None


def _raw_record(
    *,
    probabilities: Mapping[str, float],
    selected_token: str,
    mapped_intent: str,
    raw_sample: SizingSample | None,
    raw_legal: bool,
    reason: str | None,
) -> RawDecision:
    return RawDecision(
        tuple((token, float(value)) for token, value in probabilities.items()),
        selected_token,
        mapped_intent,
        raw_sample,
        raw_legal,
        reason,
    )


def repair_decision(
    *,
    seat: int,
    selected_token: str,
    mapped_intent: str,
    probabilities: Mapping[str, float],
    raw_sample: SizingSample | None,
    legal: LegalActions,
    pot_chips: int,
    session_seed: int,
    hand_number: int,
    decision_index: int,
) -> tuple[RawDecision, ExecutedDecision]:
    """Resolve one unmasked prediction against authoritative engine legality."""

    if selected_token == "ACTION_FOLD":
        if legal.to_call == 0:
            raw = _raw_record(
                probabilities=probabilities,
                selected_token=selected_token,
                mapped_intent=mapped_intent,
                raw_sample=None,
                raw_legal=False,
                reason="fold selected while checking is free",
            )
            return raw, ExecutedDecision(
                ActionType.CHECK,
                0,
                None,
                "ACTION_PASSIVE",
                True,
                "fold-when-checking-free",
            )
        raw = _raw_record(
            probabilities=probabilities,
            selected_token=selected_token,
            mapped_intent=mapped_intent,
            raw_sample=None,
            raw_legal=ActionType.FOLD in legal.actions,
            reason=None,
        )
        return raw, ExecutedDecision(
            ActionType.FOLD, 0, None, "ACTION_FOLD", False, None
        )

    if selected_token == "ACTION_PASSIVE":
        operation = _passive(legal)
        raw_legal = operation in legal.actions
        raw = _raw_record(
            probabilities=probabilities,
            selected_token=selected_token,
            mapped_intent=mapped_intent,
            raw_sample=None,
            raw_legal=raw_legal,
            reason=None if raw_legal else "passive action is unavailable",
        )
        if not raw_legal:
            raise ValueError("engine exposed no legal passive action")
        return raw, ExecutedDecision(
            operation,
            min(legal.to_call, legal.remaining_stack),
            None,
            "ACTION_PASSIVE",
            False,
            None,
        )

    aggressive = _aggressive_action(legal)
    if selected_token == "ACTION_ALL_IN":
        amount = legal.remaining_stack
        if amount <= legal.to_call:
            operation = _passive(legal)
            raw_legal = operation in legal.actions
            raw = _raw_record(
                probabilities=probabilities,
                selected_token=selected_token,
                mapped_intent=mapped_intent,
                raw_sample=None,
                raw_legal=raw_legal,
                reason=None if raw_legal else "all-in call is unavailable",
            )
            return raw, ExecutedDecision(
                operation,
                amount,
                None,
                "ACTION_PASSIVE",
                not raw_legal,
                None if raw_legal else "all-in-call-unavailable",
            )
        in_bounds = (
            aggressive is not None
            and legal.minimum_aggressive_contribution is not None
            and legal.maximum_aggressive_contribution is not None
            and legal.minimum_aggressive_contribution
            <= amount
            <= legal.maximum_aggressive_contribution
        )
        raw = _raw_record(
            probabilities=probabilities,
            selected_token=selected_token,
            mapped_intent=mapped_intent,
            raw_sample=None,
            raw_legal=in_bounds,
            reason=None if in_bounds else "all-in aggression is unavailable",
        )
        if in_bounds:
            assert aggressive is not None
            return raw, ExecutedDecision(
                aggressive,
                amount,
                legal.street_contribution + amount,
                "ACTION_ALL_IN",
                False,
                None,
            )

    if aggressive is None:
        operation = _passive(legal)
        raw = _raw_record(
            probabilities=probabilities,
            selected_token=selected_token,
            mapped_intent=mapped_intent,
            raw_sample=raw_sample,
            raw_legal=False,
            reason="aggression is unavailable",
        )
        contribution = min(legal.to_call, legal.remaining_stack)
        return raw, ExecutedDecision(
            operation,
            contribution,
            None,
            "ACTION_PASSIVE",
            True,
            "aggression-unavailable",
        )

    minimum = legal.minimum_aggressive_contribution
    maximum = legal.maximum_aggressive_contribution
    if minimum is None or maximum is None:
        raise ValueError("engine omitted aggressive contribution bounds")
    amount = None if raw_sample is None else raw_sample.sampled_amount
    raw_legal = amount is not None and minimum <= amount <= maximum
    raw = _raw_record(
        probabilities=probabilities,
        selected_token=selected_token,
        mapped_intent=mapped_intent,
        raw_sample=raw_sample,
        raw_legal=raw_legal,
        reason=None if raw_legal else "raw aggressive size is outside engine bounds",
    )
    if raw_legal:
        assert amount is not None
        committed = (
            "ACTION_ALL_IN" if amount == legal.remaining_stack else selected_token
        )
        return raw, ExecutedDecision(
            aggressive,
            amount,
            legal.street_contribution + amount,
            committed,
            False,
            None,
        )

    if raw_sample is not None:
        first = max(raw_sample.interval.first_chip, minimum)
        last = min(raw_sample.interval.last_chip, maximum)
        if first <= last:
            repaired = sample_interval(
                raw_sample.interval,
                pot_chips=pot_chips,
                session_seed=session_seed,
                hand_number=hand_number,
                physical_seat=seat,
                decision_index=decision_index,
                suffix="legal-intersection",
                first_chip=first,
                last_chip=last,
            )
            assert repaired.sampled_amount is not None
            repaired_amount = repaired.sampled_amount
            committed = (
                "ACTION_ALL_IN"
                if repaired_amount == legal.remaining_stack
                else selected_token
            )
            return raw, ExecutedDecision(
                aggressive,
                repaired_amount,
                legal.street_contribution + repaired_amount,
                committed,
                True,
                "resampled-legal-intersection",
                repaired,
            )

    reference = minimum if amount is None else amount
    nearest = min(max(reference, minimum), maximum)
    committed = "ACTION_ALL_IN" if nearest == legal.remaining_stack else _token_for_amount(
        nearest, pot_chips
    )
    return raw, ExecutedDecision(
        aggressive,
        nearest,
        legal.street_contribution + nearest,
        committed,
        True,
        "nearest-legal-aggressive-size",
        outside_predicted_interval=True,
    )


def _token_for_amount(amount: int, pot_chips: int) -> str:
    from decimal import Decimal

    from poker_pipeline.tokenizer import range_label

    return f"RANGE_{range_label(Decimal(amount) / Decimal(pot_chips))}"
