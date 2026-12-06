import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.tasks.execution import select_reachable_mission_goal
from vlm_dog.tasks.mission import MissionGoal, MissionScene, MissionSpec


class FakePlanner:
    def __init__(self, accepted_goals):
        self.accepted_goals = set(accepted_goals)
        self.calls = []

    def plan(self, occupancy, start, goal, safety_dilation=1):
        self.calls.append((start, goal, safety_dilation))
        if tuple(goal) in self.accepted_goals:
            return [start, goal]
        return []


def make_mission(*goals):
    return MissionSpec(
        name="test",
        description="",
        scene=MissionScene(
            start=(0.0, 0.0),
            instruction="去绿色箱子旁边",
            target_color="green",
            target=(11.0, 4.0, 0.45),
            decoys=(),
        ),
        goals=tuple(goals),
    )


class MissionSelectionTest(unittest.TestCase):
    def test_skips_unreachable_goal_and_selects_next(self):
        mission = make_mission(
            MissionGoal("a", "pose", "A", pose=(1.0, 1.0), on_failure="skip"),
            MissionGoal("b", "pose", "B", pose=(2.0, 2.0)),
        )
        planner = FakePlanner([(2.0, 2.0)])
        selection = select_reachable_mission_goal(
            planner, object(), (0.0, 0.0), mission, None, 0.9, 8
        )
        self.assertEqual(selection.goal_index, 1)
        self.assertEqual(selection.goal.goal_id, "b")
        self.assertEqual(selection.waypoint, (2.0, 2.0))
        self.assertEqual(len(selection.skipped_goals), 1)
        self.assertEqual(selection.skipped_goals[0].goal.goal_id, "a")
        self.assertIsNone(selection.failure_reason)

    def test_abort_stops_at_unreachable_goal(self):
        mission = make_mission(
            MissionGoal("a", "pose", "A", pose=(1.0, 1.0)),
            MissionGoal("b", "pose", "B", pose=(2.0, 2.0)),
        )
        planner = FakePlanner([(2.0, 2.0)])
        selection = select_reachable_mission_goal(
            planner, object(), (0.0, 0.0), mission, None, 0.9, 8
        )
        self.assertEqual(selection.goal.goal_id, "a")
        self.assertIn("A", selection.failure_reason)
        self.assertEqual(selection.skipped_goals, ())

    def test_all_remaining_goals_skipped_returns_failure(self):
        mission = make_mission(
            MissionGoal("a", "pose", "A", pose=(1.0, 1.0), on_failure="skip"),
            MissionGoal("b", "pose", "B", pose=(2.0, 2.0), on_failure="skip"),
        )
        planner = FakePlanner([])
        selection = select_reachable_mission_goal(
            planner, object(), (0.0, 0.0), mission, None, 0.9, 8
        )
        self.assertIsNone(selection.goal)
        self.assertEqual(len(selection.skipped_goals), 2)
        self.assertIn("所有剩余", selection.failure_reason)

    def test_invalid_start_index_is_rejected(self):
        mission = make_mission(MissionGoal("a", "pose", "A", pose=(1.0, 1.0)))
        with self.assertRaises(ValueError):
            select_reachable_mission_goal(
                FakePlanner([]), object(), (0.0, 0.0), mission, None, 0.9, 8, 1
            )


if __name__ == "__main__":
    unittest.main()
