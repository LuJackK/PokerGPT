from __future__ import annotations

import unittest

from poker_play.controllers import ScriptedRuntime
from poker_play.harness import PlayHarness, SetupOptions
from poker_play.model_runtime import read_validated_meta


class PlayHarnessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = PlayHarness(
            ScriptedRuntime(read_validated_meta(), ["ACTION_PASSIVE"])
        )

    def test_ready_state_has_six_default_controllers(self) -> None:
        state = self.harness.snapshot()
        self.assertEqual(state["status"], "READY")
        self.assertEqual(len(state["controllers"]), 6)

    def test_human_cards_are_hidden_until_handoff_confirmation(self) -> None:
        state = self.harness.setup(
            SetupOptions(human_count=6, random_seed=1337, fixed_button=True)
        )
        self.assertEqual(state["status"], "ACTIVE")
        self.assertTrue(state["handoff_required"])
        self.assertIsNone(state["legal"])
        self.assertTrue(all(seat["private_cards"] is None for seat in state["seats"]))

        actor = state["actor_seat"]
        revealed = self.harness.reveal(
            seat=actor,
            expected_event_sequence=state["event_sequence"],
        )
        cards_by_seat = {
            seat["seat"]: seat["private_cards"] for seat in revealed["seats"]
        }
        self.assertEqual(len(cards_by_seat[actor]), 2)
        self.assertTrue(
            all(cards is None for seat, cards in cards_by_seat.items() if seat != actor)
        )
        self.assertEqual(revealed["legal"]["seat"], actor)

    def test_stale_and_unconfirmed_human_actions_are_rejected(self) -> None:
        state = self.harness.setup(SetupOptions(human_count=6, random_seed=13))
        actor = state["actor_seat"]
        with self.assertRaisesRegex(ValueError, "pass-and-play"):
            self.harness.act(
                seat=actor,
                action="CALL",
                expected_event_sequence=state["event_sequence"],
            )
        with self.assertRaisesRegex(ValueError, "stale command"):
            self.harness.reveal(
                seat=actor,
                expected_event_sequence=state["event_sequence"] - 1,
            )

    def test_open_cards_mode_exposes_all_hands_without_handoff(self) -> None:
        state = self.harness.setup(
            SetupOptions(human_count=6, random_seed=1337, show_all_cards=True)
        )
        self.assertFalse(state["handoff_required"])
        self.assertEqual(state["legal"]["seat"], state["actor_seat"])
        self.assertTrue(
            all(len(seat["private_cards"]) == 2 for seat in state["seats"])
        )

    def test_automatic_play_can_advance_one_visible_turn_at_a_time(self) -> None:
        state = self.harness.setup(
            SetupOptions(human_count=0, random_seed=2027),
            run_automatic=False,
        )
        self.assertEqual(state["status"], "ACTIVE")
        before = state["event_sequence"]
        advanced = self.harness.advance_bot_once()
        self.assertGreater(advanced["event_sequence"], before)
        self.assertEqual(len(advanced["bot_telemetry"]), 1)

    def test_zero_human_table_completes_and_transcript_hides_deal_events(
        self,
    ) -> None:
        state = self.harness.setup(
            SetupOptions(
                human_count=0,
                random_seed=2027,
                initial_button_seat=3,
            )
        )
        self.assertEqual(state["status"], "COMPLETE")
        self.assertEqual(sum(seat["stack"] for seat in state["seats"]), 60_000)
        self.assertEqual(state["pot"], 0)
        self.assertTrue(state["can_start_next_hand"])
        self.assertGreater(len(state["bot_telemetry"]), 0)
        self.assertTrue(
            all(item["model_status"] == "READY" for item in state["bot_telemetry"])
        )

        transcript = self.harness.public_transcript()
        kinds = {event["kind"] for event in transcript["events"]}
        self.assertNotIn("PRIVATE_CARDS_DEALT", kinds)
        self.assertEqual(transcript["format"], "pokergpt-play-model-transcript-v2")

    def test_next_hand_rotates_button_and_resets_stacks(self) -> None:
        first = self.harness.setup(
            SetupOptions(
                human_count=0,
                random_seed=4099,
                initial_button_seat=6,
                fixed_button=False,
            )
        )
        self.assertEqual(first["button_seat"], 6)

        second = self.harness.next_hand()
        self.assertEqual(second["hand_number"], 2)
        self.assertEqual(second["button_seat"], 1)
        self.assertEqual(second["status"], "COMPLETE")
        self.assertEqual(sum(seat["stack"] for seat in second["seats"]), 60_000)

    def test_explicit_seat_assignment_is_preserved(self) -> None:
        state = self.harness.setup(
            SetupOptions(
                human_count=2,
                seat_controllers=("BOT", "HUMAN", "BOT", "BOT", "HUMAN", "BOT"),
            )
        )
        controllers = {
            item["seat"]: item["controller"] for item in state["controllers"]
        }
        self.assertEqual(controllers[2], "HUMAN")
        self.assertEqual(controllers[5], "HUMAN")
        self.assertEqual(
            sum(controller == "HUMAN" for controller in controllers.values()),
            2,
        )

    def test_one_human_five_bot_hand_is_complete_and_deterministic(self) -> None:
        def play_once():
            harness = PlayHarness(
                ScriptedRuntime(read_validated_meta(), ["ACTION_PASSIVE"])
            )
            state = harness.setup(
                SetupOptions(human_count=1, random_seed=8128, fixed_button=True)
            )
            while state["status"] == "ACTIVE":
                seat = state["actor_seat"]
                state = harness.reveal(
                    seat=seat,
                    expected_event_sequence=state["event_sequence"],
                )
                action = "CALL" if "CALL" in state["legal"]["actions"] else "CHECK"
                state = harness.act(
                    seat=seat,
                    action=action,
                    expected_event_sequence=state["event_sequence"],
                )
            return state, harness.public_transcript()

        first_state, first = play_once()
        second_state, second = play_once()
        self.assertEqual(first["events"], second["events"])
        self.assertEqual(first["bot_telemetry"], second["bot_telemetry"])
        self.assertEqual(first_state["pot"], 0)
        self.assertEqual(
            sum(seat["stack"] for seat in first_state["seats"]), 60_000
        )


if __name__ == "__main__":
    unittest.main()
