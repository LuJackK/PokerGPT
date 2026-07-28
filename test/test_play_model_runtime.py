from __future__ import annotations

import os
from contextlib import nullcontext

import pytest

from poker_play.engine import HoldemEngine
from poker_play.model_runtime import ModelRuntime, read_validated_meta
from poker_play.trajectory_manager import TrajectoryManager


def test_bundle_metadata_is_streamed_and_validated() -> None:
    meta = read_validated_meta()
    assert meta["version"] == "0.8.1"
    assert meta["format"] == "pluribus_6max_100bb_spr_position_single_decision_v5"
    assert meta["vocab_size"] == 105
    assert meta["block_size"] == 320
    assert len(meta["decision_tokens"]) == 13


@pytest.mark.skipif(
    os.environ.get("POKERGPT_REAL_MODEL_SMOKE") != "1",
    reason="set POKERGPT_REAL_MODEL_SMOKE=1 for the pinned CPU/CUDA checkpoint smoke",
)
def test_real_checkpoint_matches_frozen_direct_argmax_path() -> None:
    import torch

    from poker_model.decision import decision_distribution

    first = ModelRuntime.shared()
    second = ModelRuntime.shared()
    assert first is second
    engine = HoldemEngine(button_seat=1, seed=7)
    actor = engine.actor_seat
    assert actor is not None
    manager = TrajectoryManager(engine, bot_seats=[actor], meta=first.meta)
    prefix = manager.prepare(actor, engine)
    legal = engine.legal_actions()
    prediction = first.predict(
        prefix.ids, to_call=legal.to_call, current_bet=legal.current_bet
    )

    idx = torch.tensor([prefix.ids], dtype=torch.long, device=first.device)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if first.device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        logits, _ = first.model(idx)
    frozen = decision_distribution(logits[0, -1], first.meta)
    expected = tuple(float(value) for value in frozen.probabilities.float().cpu())
    actual = tuple(value for _, value in prediction.probabilities)
    tolerance = 1e-4 if first.precision == "bf16" else 1e-7
    assert actual == pytest.approx(expected, abs=tolerance)
    expected_token = frozen.tokens[int(frozen.probabilities.argmax().item())]
    assert prediction.selected_token == expected_token
    assert prediction.checkpoint_step == 7750
