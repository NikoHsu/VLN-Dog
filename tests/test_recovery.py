import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.navigation.recovery import (
    NavigationProgressMonitor,
    plan_pose_recovery_route,
    plan_recovery_route,
    plan_target_standoff_route,
    pose_recovery_candidates,
    recovery_goal_candidates,
)


class NavigationProgressMonitorTest(unittest.TestCase):
    def test_stall_fires_after_window_without_progress(self):
        monitor = NavigationProgressMonitor(stall_window_steps=5, min_progress_m=0.1)
        monitor.reset(10.0, step=0)
        for step in range(1, 5):
            self.assertFalse(monitor.update(step, 9.95))
        self.assertTrue(monitor.update(5, 9.95))
        self.assertEqual(monitor.stall_events, 1)

    def test_meaningful_progress_postpones_stall(self):
        monitor = NavigationProgressMonitor(stall_window_steps=5, min_progress_m=0.1)
        monitor.reset(10.0, step=0)
        self.assertFalse(monitor.update(1, 9.8))
        for step in range(2, 6):
            self.assertFalse(monitor.update(step, 9.8))
        self.assertTrue(monitor.update(6, 9.8))

    def test_zero_window_disables_monitor(self):
        monitor = NavigationProgressMonitor(stall_window_steps=0, min_progress_m=0.1)
        monitor.reset(10.0)
        self.assertFalse(monitor.update(1000, 10.0))

    def test_rotation_counts_as_activity_but_has_spin_cap(self):
        monitor = NavigationProgressMonitor(stall_window_steps=5, min_progress_m=0.1)
        monitor.reset(10.0, heading_rad=0.0)
        for step in range(1, 10):
            self.assertFalse(monitor.update(step, 10.0, heading_rad=0.1 * step))
        self.assertTrue(monitor.update(10, 10.0, heading_rad=1.0))


class RecoveryGoalTest(unittest.TestCase):
    def test_candidates_add_lateral_offsets(self):
        candidates = recovery_goal_candidates((10.0, 0.0), (0.0, 0.0), 0.9, attempt=1)
        expected_distance = 1.25
        self.assertAlmostEqual(candidates[0][0], 10.0 - expected_distance)
        self.assertAlmostEqual(candidates[0][1], 0.6)
        self.assertAlmostEqual(candidates[1][1], -0.6)
        self.assertAlmostEqual(candidates[2][1], 0.0)

    def test_invalid_attempt_and_same_position_are_rejected(self):
        with self.assertRaises(ValueError):
            recovery_goal_candidates((10.0, 0.0), (0.0, 0.0), 0.9, attempt=0)
        self.assertEqual(recovery_goal_candidates((1.0, 1.0), (1.0, 1.0), 0.9, 1), [])


class FakePlanner:
    def __init__(self, accepted_call):
        self.accepted_call = accepted_call
        self.calls = []

    def plan(self, occupancy, start, goal, safety_dilation=1):
        self.calls.append((start, goal, safety_dilation))
        if len(self.calls) == self.accepted_call:
            return [start, goal]
        return []


class PlanRecoveryRouteTest(unittest.TestCase):
    def test_route_uses_first_feasible_alternative(self):
        planner = FakePlanner(accepted_call=2)
        goal, path = plan_recovery_route(
            planner,
            occupancy=object(),
            robot_xy=(0.0, 0.0),
            target_xy=(10.0, 0.0),
            base_standoff_m=0.9,
            attempt=1,
            safety_dilation=3,
        )
        candidates = recovery_goal_candidates((10.0, 0.0), (0.0, 0.0), 0.9, 1)
        self.assertEqual(goal, candidates[1])
        self.assertEqual(len(planner.calls), 2)
        self.assertEqual(path, [(0.0, 0.0), candidates[1]])
        self.assertEqual(planner.calls[0][2], 3)

    def test_no_route_returns_none(self):
        planner = FakePlanner(accepted_call=-1)
        goal, path = plan_recovery_route(
            planner,
            occupancy=object(),
            robot_xy=(0.0, 0.0),
            target_xy=(10.0, 0.0),
            base_standoff_m=0.9,
            attempt=1,
        )
        self.assertIsNone(goal)
        self.assertIsNone(path)
        self.assertEqual(len(planner.calls), 3)

    def test_pose_recovery_uses_nearby_points_within_tolerance(self):
        planner = FakePlanner(accepted_call=1)
        goal, path = plan_pose_recovery_route(
            planner,
            occupancy=object(),
            robot_xy=(9.0, 3.0),
            goal_xy=(0.0, 0.0),
            attempt=1,
        )
        candidates = pose_recovery_candidates((0.0, 0.0), attempt=1)
        self.assertEqual(goal, candidates[0])
        self.assertLessEqual(abs(goal[0]), 0.25)
        self.assertEqual(path, [(9.0, 3.0), candidates[0]])

    def test_target_standoff_backs_off_until_route_is_feasible(self):
        planner = FakePlanner(accepted_call=4)
        goal, path = plan_target_standoff_route(
            planner,
            occupancy=object(),
            robot_xy=(0.0, 0.0),
            target_xy=(10.0, 0.0),
            base_standoff_m=0.9,
            safety_dilation=6,
        )

        self.assertEqual(goal, (8.2, 0.0))
        self.assertEqual(path, [(0.0, 0.0), (8.2, 0.0)])
        self.assertEqual(len(planner.calls), 4)
        self.assertEqual(planner.calls[-1][2], 6)


if __name__ == "__main__":
    unittest.main()
