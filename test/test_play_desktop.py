from __future__ import annotations

import time
import tkinter as tk

import pytest

from poker_play.controllers import ScriptedRuntime
from poker_play.desktop import PokerDesktopApp
from poker_play.harness import PlayHarness
from poker_play.model_runtime import read_validated_meta


def test_native_desktop_advances_fake_model_off_tk_thread() -> None:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display is unavailable: {exc}")
    root.withdraw()
    try:
        runtime = ScriptedRuntime(read_validated_meta(), ["ACTION_PASSIVE"])
        app = PokerDesktopApp(root, PlayHarness(runtime))
        app._maybe_prompt_handoff = lambda: None  # type: ignore[method-assign]
        app._start_table()
        deadline = time.monotonic() + 12
        while app._automatic_transition_pending and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        root.update()
        assert not app._automatic_transition_pending
        assert app.state["status"] == "ACTIVE"
        assert app.state["actor_seat"] == 1
        assert app.state["bot_telemetry"]
        assert app.state["checkpoint"]["device"] == "fake"
        assert app.state["setup"]["show_all_cards"]
        assert all(seat["private_cards"] for seat in app.state["seats"])
    finally:
        root.destroy()
