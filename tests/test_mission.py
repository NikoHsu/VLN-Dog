import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.tasks.mission import load_mission


class MissionLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "mission.yaml"
        self.config = {
            "schema_version": 1,
            "name": "test_mission",
            "scene": {
                "start": [0.0, 0.0],
                "instruction": "去绿色箱子旁边",
                "target_color": "green",
                "target": [11.0, 4.0, 0.45],
                "decoys": [[9.0, 0.0, "blue"], [7.0, -1.5, "red"]],
            },
            "goals": [
                {"id": "nurse", "kind": "pose", "label": "护士站", "pose": [4.0, 1.8]},
                {
                    "id": "green",
                    "kind": "tracked_target",
                    "label": "绿色箱子",
                    "standoff": 0.9,
                },
            ],
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_config(self):
        with self.path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(self.config, file, allow_unicode=True)

    def test_valid_mission_is_loaded(self):
        self.write_config()
        mission = load_mission(self.path)
        self.assertEqual(mission.name, "test_mission")
        self.assertEqual(mission.scene.target_color, "green")
        self.assertEqual(mission.goals[0].pose, (4.0, 1.8))
        self.assertEqual(mission.goals[1].kind, "tracked_target")
        self.assertEqual(mission.goals[1].max_retries, 0)
        self.assertEqual(mission.goals[1].on_failure, "abort")

    def test_failure_policy_is_loaded(self):
        self.config["goals"][1]["max_retries"] = 2
        self.config["goals"][1]["on_failure"] = "skip"
        self.write_config()
        mission = load_mission(self.path)
        self.assertEqual(mission.goals[1].max_retries, 2)
        self.assertEqual(mission.goals[1].on_failure, "skip")

    def test_negative_retries_are_rejected(self):
        self.config["goals"][0]["max_retries"] = -1
        self.write_config()
        with self.assertRaisesRegex(ValueError, "max_retries"):
            load_mission(self.path)

    def test_non_integer_retries_are_rejected(self):
        self.config["goals"][0]["max_retries"] = 1.5
        self.write_config()
        with self.assertRaisesRegex(ValueError, "max_retries"):
            load_mission(self.path)

    def test_invalid_failure_action_is_rejected(self):
        self.config["goals"][0]["on_failure"] = "ignore"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "on_failure"):
            load_mission(self.path)

    def test_duplicate_goal_id_is_rejected(self):
        self.config["goals"][1]["id"] = "nurse"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "重复"):
            load_mission(self.path)

    def test_missing_tracked_target_is_rejected(self):
        self.config["goals"] = [self.config["goals"][0]]
        self.write_config()
        with self.assertRaisesRegex(ValueError, "tracked_target"):
            load_mission(self.path)

    def test_decoy_cannot_reuse_target_color(self):
        self.config["scene"]["decoys"][0][2] = "green"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "干扰物"):
            load_mission(self.path)


if __name__ == "__main__":
    unittest.main()
