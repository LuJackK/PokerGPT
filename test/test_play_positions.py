from __future__ import annotations

import unittest

from poker_play.positions import assign_positions, clockwise_seat


class PositionTests(unittest.TestCase):
    def test_six_max_positions_follow_the_physical_button(self) -> None:
        positions = assign_positions(6)

        self.assertEqual(positions.position_for(6), "BUTTON")
        self.assertEqual(positions.position_for(1), "SMALL_BLIND")
        self.assertEqual(positions.position_for(2), "BIG_BLIND")
        self.assertEqual(positions.position_for(3), "UTG")
        self.assertEqual(positions.position_for(4), "HIJACK")
        self.assertEqual(positions.position_for(5), "CUTOFF")
        self.assertEqual(
            positions.engine_index_to_seat,
            (1, 2, 3, 4, 5, 6),
        )

    def test_clockwise_rotation_wraps(self) -> None:
        self.assertEqual(clockwise_seat(6), 1)
        self.assertEqual(clockwise_seat(5, 3), 2)


if __name__ == "__main__":
    unittest.main()
