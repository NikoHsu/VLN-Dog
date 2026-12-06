import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.navigation.global_planner import AStarPlanner


class AStarStartInflationTest(unittest.TestCase):
    def test_robot_inside_inflation_can_plan_out_without_crossing_wall(self):
        grid = np.zeros((40, 40), dtype=np.uint8)
        grid[:26, 20] = 1
        planner = AStarPlanner(
            grid_resolution=0.1,
            heuristic_weight=1.2,
            min_distance_to_goal=0.05,
        )
        # Start one cell from the wall: safety_dilation=3 makes the start invalid.
        start = (2.1, 2.0)
        goal = (1.0, 2.0)
        path = planner.plan(grid, start, goal, safety_dilation=3)

        self.assertTrue(path)
        for x, y in path:
            self.assertEqual(grid[int(y / 0.1), int(x / 0.1)], 0)

    def test_start_inside_real_obstacle_still_fails(self):
        grid = np.zeros((20, 20), dtype=np.uint8)
        grid[5, 5] = 1
        planner = AStarPlanner(grid_resolution=0.1)
        self.assertEqual(
            planner.plan(grid, (0.55, 0.55), (1.0, 1.0), safety_dilation=2),
            [],
        )


if __name__ == "__main__":
    unittest.main()
