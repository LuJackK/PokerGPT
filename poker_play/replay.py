from __future__ import annotations

from typing import Any, Mapping

from .config import SessionConfig
from .engine import ActionCommand, ActionType, HoldemEngine
from .events import PLAYER_ACTED, PRIVATE_CARDS_DEALT


def replay_public_transcript(transcript: Mapping[str, Any]) -> HoldemEngine:
    """Replay canonical accepted commands and verify every public event."""

    if transcript.get("format") != "pokergpt-play-model-transcript-v2":
        raise ValueError("unsupported play transcript format")
    hand_number = int(transcript["hand_number"])
    session_seed = int(transcript["session_seed"])
    button_seat = int(transcript["button_seat"])
    seed = SessionConfig(random_seed=session_seed).hand_seed(hand_number)
    engine = HoldemEngine(
        button_seat=button_seat,
        hand_number=hand_number,
        seed=seed,
    )
    expected_events = list(transcript["events"])
    for item in expected_events:
        if item["kind"] != PLAYER_ACTED:
            continue
        payload = item["payload"]
        action = ActionType(str(payload["action"]))
        contribution = (
            int(payload["contribution"])
            if action in (ActionType.BET, ActionType.RAISE)
            else None
        )
        engine.apply_action(
            ActionCommand(int(payload["seat"]), action, contribution)
        )
    actual_events = [
        event.to_dict()
        for event in engine.events
        if event.kind != PRIVATE_CARDS_DEALT
    ]
    if actual_events != expected_events:
        raise ValueError("replayed public events differ from the transcript")
    return engine
