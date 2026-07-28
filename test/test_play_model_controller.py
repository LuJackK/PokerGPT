from __future__ import annotations

from poker_play.controllers import PokerGPTController, ScriptedRuntime
from poker_play.engine import HoldemEngine
from poker_play.model_runtime import read_validated_meta
from poker_play.harness import PlayHarness, SetupOptions
from poker_play.replay import replay_public_transcript
from poker_play.trajectory_manager import TrajectoryManager


def test_repaired_action_only_commits_executed_context() -> None:
    meta = read_validated_meta()
    runtime = ScriptedRuntime(meta, ["RANGE_0_TO_0.25"])
    controller = PokerGPTController(runtime)
    engine = HoldemEngine(button_seat=1, seed=17)
    actor = engine.actor_seat
    assert actor is not None
    other = 5
    manager = TrajectoryManager(engine, bot_seats=[actor, other], meta=meta)

    telemetry = controller.advance_one(
        engine=engine, trajectories=manager, session_seed=99
    )
    assert telemetry.raw_prediction.selected_token == "RANGE_0_TO_0.25"
    assert telemetry.executed_decision.repair_required
    assert telemetry.executed_decision.contribution == 200
    assert telemetry.executed_decision.committed_hero_token == "RANGE_1_TO_1.5"

    actor_tokens = manager.trajectory_for(actor).tokens
    other_tokens = manager.trajectory_for(other).tokens
    assert actor_tokens[-1] == "RANGE_1_TO_1.5"
    assert "RANGE_0_TO_0.25" not in actor_tokens
    assert "ACTION_RAISE" in other_tokens
    assert other_tokens[-1] == "RANGE_1_TO_1.5"


def test_model_transcript_replays_public_actions_and_awards() -> None:
    meta = read_validated_meta()
    harness = PlayHarness(ScriptedRuntime(meta, ["ACTION_PASSIVE"]))
    state = harness.setup(
        SetupOptions(human_count=0, random_seed=4099, initial_button_seat=2)
    )
    transcript = harness.public_transcript()
    replayed = replay_public_transcript(transcript)
    assert replayed.is_complete
    assert replayed.pot == 0
    assert sum(replayed.stack_for(seat) for seat in range(1, 7)) == 60_000
    assert state["awards"]
