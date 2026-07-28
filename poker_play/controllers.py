from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from .engine import HoldemEngine
from .model_runtime import RawPrediction
from .repair import ExecutedDecision, RawDecision, repair_decision
from .sizing import sample_token
from .trajectory import executed_hero_token
from .trajectory_manager import TrajectoryManager


class PredictionRuntime(Protocol):
    meta: Any

    def predict(
        self,
        prefix_ids: tuple[int, ...] | list[int],
        *,
        to_call: int = 0,
        current_bet: int = 0,
        remaining_stack: int | None = None,
    ) -> RawPrediction: ...

    def status(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class ControllerTelemetry:
    seat: int
    decision_index: int
    raw_prediction: RawPrediction
    raw_decision: RawDecision
    executed_decision: ExecutedDecision
    event_sequence: int
    pot_before_action: int

    def to_dict(self) -> dict[str, object]:
        raw = self.raw_decision.to_dict()
        executed = self.executed_decision.to_dict()
        return {
            "seat": self.seat,
            "controller": "POKERGPT_V081",
            "model_status": "READY",
            "decision_index": self.decision_index,
            "selected_token": self.raw_prediction.selected_token,
            "confidence": max(self.raw_prediction.probability_map.values()),
            "probabilities": self.raw_prediction.probability_map,
            "mapped_action": self.raw_prediction.mapped_intent,
            "sampled_interval": raw["raw_interval"],
            "sampled_contribution": (
                None
                if self.raw_decision.raw_sample is None
                else self.raw_decision.raw_sample.sampled_amount
            ),
            "raw_legal": self.raw_decision.raw_legal,
            "raw_diagnostic_reason": self.raw_decision.diagnostic_reason,
            "repair_required": self.executed_decision.repair_required,
            "repair_reason": self.executed_decision.repair_reason,
            "executed_action": self.executed_decision.operation.value,
            "executed_contribution": self.executed_decision.contribution,
            "executed_raise_to": self.executed_decision.raise_to_amount,
            "committed_hero_token": self.executed_decision.committed_hero_token,
            "event_sequence": self.event_sequence,
            "pot_before_action": self.pot_before_action,
            "inference": self.raw_prediction.to_dict(),
            "raw": raw,
            "executed": executed,
        }


class PokerGPTController:
    def __init__(self, runtime: PredictionRuntime) -> None:
        self.runtime = runtime

    def advance_one(
        self,
        *,
        engine: HoldemEngine,
        trajectories: TrajectoryManager,
        session_seed: int,
    ) -> ControllerTelemetry:
        seat = engine.actor_seat
        if seat is None:
            raise ValueError("active model turn has no actor")
        prepared = trajectories.prepare(seat, engine)
        legal = engine.legal_actions()
        prediction = self.runtime.predict(
            prepared.ids,
            to_call=legal.to_call,
            current_bet=legal.current_bet,
            remaining_stack=legal.remaining_stack,
        )
        sample = (
            sample_token(
                prediction.selected_token,
                pot_chips=engine.pot,
                session_seed=session_seed,
                hand_number=engine.hand_number,
                physical_seat=seat,
                decision_index=prepared.decision_index,
            )
            if prediction.selected_token.startswith("RANGE_")
            else None
        )
        raw, executed = repair_decision(
            seat=seat,
            selected_token=prediction.selected_token,
            mapped_intent=prediction.mapped_intent,
            probabilities=prediction.probability_map,
            raw_sample=sample,
            legal=legal,
            pot_chips=engine.pot,
            session_seed=session_seed,
            hand_number=engine.hand_number,
            decision_index=prepared.decision_index,
        )
        try:
            event = engine.apply_action(executed.command(seat))
        except Exception:
            trajectories.trajectory_for(seat).discard_pending()
            raise
        actual_hero_token = executed_hero_token(event)
        if actual_hero_token != executed.committed_hero_token:
            raise RuntimeError(
                "repair result does not match the action accepted by the engine: "
                f"{executed.committed_hero_token} != {actual_hero_token}"
            )
        trajectories.commit_after_action(
            engine,
            actor_seat=seat,
            actor_hero_token=actual_hero_token,
        )
        return ControllerTelemetry(
            seat,
            prepared.decision_index,
            prediction,
            raw,
            executed,
            event.sequence,
            int(event.payload["pot_before_action"]),
        )


class ScriptedRuntime:
    """Deterministic fake runtime for engine, desktop, and transcript tests."""

    def __init__(self, meta: Any, tokens: Iterable[str]) -> None:
        self.meta = meta
        self._tokens = tuple(tokens)
        if not self._tokens:
            raise ValueError("scripted runtime requires at least one token")
        self._cursor = 0

    def predict(
        self,
        prefix_ids: tuple[int, ...] | list[int],
        *,
        to_call: int = 0,
        current_bet: int = 0,
        remaining_stack: int | None = None,
    ) -> RawPrediction:
        token = self._tokens[self._cursor % len(self._tokens)]
        self._cursor += 1
        probabilities = tuple(
            (item, 1.0 if item == token else 0.0)
            for item in self.meta["decision_tokens"]
        )
        if token == "ACTION_FOLD":
            intent = "FOLD"
        elif token == "ACTION_PASSIVE":
            intent = "CALL" if to_call else "CHECK"
        elif (
            token == "ACTION_ALL_IN"
            and remaining_stack is not None
            and remaining_stack <= to_call
        ):
            intent = "CALL"
        else:
            intent = "RAISE" if current_bet else "BET"
        return RawPrediction(
            probabilities,
            token,
            intent,
            "fake",
            "fp32",
            0.0,
            "scripted",
            0,
            len(prefix_ids),
        )

    def status(self) -> dict[str, object]:
        return {
            "label": "Deterministic scripted test runtime",
            "ready": True,
            "device": "fake",
            "precision": "fp32",
            "checkpoint_sha256": "scripted",
            "bundle_sha256": "scripted",
        }
