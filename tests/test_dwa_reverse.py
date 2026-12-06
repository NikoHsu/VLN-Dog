import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.navigation.local_planner import DWAParams, DWAPlanner


def build_planner() -> DWAPlanner:
    planner = DWAPlanner(
        DWAParams(
            predict_time=1.0,
            dt=0.1,
            max_linear_vel=0.5,
            max_reverse_vel=0.3,
            max_angular_vel=0.8,
            linear_resolution=0.1,
            angular_resolution=0.2,
            obstacle_safety=0.1,
            grid_resolution=0.1,
            lookahead=0.8,
        )
    )
    planner.set_occupancy_grid(np.zeros((100, 100), dtype=np.uint8))
    return planner


class DWAReverseTest(unittest.TestCase):
    def test_reverse_command_is_selected_for_short_goal_behind(self):
        planner = build_planner()
        linear, _ = planner.step([(5.0, 5.0), (3.5, 5.0)], (5.0, 5.0, 0.0))
        self.assertLess(linear, 0.0)

    def test_forward_command_is_still_selected_for_goal_ahead(self):
        planner = build_planner()
        linear, _ = planner.step([(5.0, 5.0), (7.0, 5.0)], (5.0, 5.0, 0.0))
        self.assertGreater(linear, 0.0)

    def test_far_goal_behind_prefers_turning_instead_of_reversing(self):
        planner = build_planner()
        linear, angular = planner.step([(5.0, 5.0), (-5.0, 5.0)], (5.0, 5.0, 0.0))
        self.assertGreater(linear, 0.0)
        self.assertLessEqual(linear, planner.params.turn_linear_vel)
        self.assertNotEqual(angular, 0.0)

    def test_lookahead_advances_along_path_when_robot_is_off_path(self):
        path = [(index * 0.5, 0.0) for index in range(21)]
        target = DWAPlanner._nearest_on_path(path, (5.0, 2.0), lookahead=1.5)
        self.assertAlmostEqual(target[0], 6.5)
        self.assertAlmostEqual(target[1], 0.0)


if __name__ == "__main__":
    unittest.main()
