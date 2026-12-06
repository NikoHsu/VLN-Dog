import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.control.robot_profiles import get_robot_profile, load_robot_profiles


class RobotProfileTest(unittest.TestCase):
    def test_project_profiles_are_loaded(self):
        profiles = load_robot_profiles(PROJECT_ROOT / "config/robots.yaml")
        self.assertEqual(set(profiles), {"go2", "spot"})
        self.assertEqual(profiles["go2"].action_scale, 0.25)
        self.assertEqual(profiles["spot"].action_scale, 0.2)
        self.assertAlmostEqual(profiles["spot"].physics_dt, 0.002)
        self.assertEqual(profiles["spot"].camera_parent, "body")

    def test_unknown_profile_is_rejected(self):
        with self.assertRaisesRegex(KeyError, "未知机器人"):
            get_robot_profile(PROJECT_ROOT / "config/robots.yaml", "anymal")

    def test_invalid_asset_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "robots.yaml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "profiles": {
                            "bad": {
                                "asset": "unknown",
                                "policy": "x.pt",
                                "action_scale": 0.2,
                                "physics_dt": 0.002,
                                "policy_dt": 0.02,
                                "settle_steps": 100,
                                "initial_height": 0.5,
                                "camera_parent": "body",
                                "camera_pos": [0, 0, 0],
                                "camera_rot": [1, 0, 0, 0],
                                "follow_camera_distance": 3.0,
                                "follow_camera_height": 1.0,
                                "scan_turn_mode": "teleport",
                                "safety_dilation_cells": 6,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "asset"):
                load_robot_profiles(path)


if __name__ == "__main__":
    unittest.main()
