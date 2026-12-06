import sys
import tempfile
import unittest
import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.tasks.destinations import (
    DestinationNotFoundError,
    DestinationRegistry,
    destination_waypoint,
    is_stop_command,
    load_destinations,
    nearest_instance_to,
    normalize_command_text,
    select_nearest_reachable_instance,
)


class DestinationRegistryTest(unittest.TestCase):
    def setUp(self):
        self.registry = DestinationRegistry.from_yaml(
            PROJECT_ROOT / "config/destinations.yaml"
        )

    def test_normalizes_conversational_prefix_and_suffix(self):
        self.assertEqual(normalize_command_text("请带我去护士站旁边！"), "护士站")
        self.assertEqual(normalize_command_text("导航到 左侧楼梯。"), "左侧楼梯")

    def test_resolves_common_chinese_commands(self):
        cases = {
            "去护士站": "nurse_station",
            "请带我去前台": "nurse_station",
            "导航到左侧楼梯": "left_stairs",
            "去上楼楼梯": "left_stairs",
            "去下楼楼梯": "west_stairs",
            "下楼梯": "west_stairs",
            "去走廊尽头的门": "corridor_end_door",
            "去走廊尽头的房间": "corridor_end_door",
            "去饮水机旁边": "water_dispenser",
            "自动贩卖机那里": "vending_machine",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.registry.resolve(text).destination_id, expected)

    def test_resolves_numbered_ward_instances(self):
        for text, expected_id, expected_label in (
            ("去第三个病房", "ward", "三号病房"),
            ("去3号病房", "ward", "三号病房"),
            ("导航到第八个病房", "ward", "八号病房"),
        ):
            with self.subTest(text=text):
                destination, instance = self.registry.resolve_with_instance(text)
                self.assertEqual(destination.destination_id, "ward")
                self.assertIsNotNone(instance)
                self.assertEqual(instance.label, expected_label)

        destination, instance = self.registry.resolve_with_instance("去病房")
        self.assertEqual(destination.destination_id, "ward")
        self.assertIsNone(instance)

        with self.assertRaisesRegex(DestinationNotFoundError, "只有 8 个"):
            self.registry.resolve_with_instance("去第九个病房")

    def test_unknown_destination_reports_available_names(self):
        with self.assertRaisesRegex(DestinationNotFoundError, "可用目的地"):
            self.registry.resolve("去放射科")

    def test_stop_commands_are_recognized(self):
        self.assertTrue(is_stop_command("停止"))
        self.assertTrue(is_stop_command("结束导航。"))
        self.assertTrue(is_stop_command("退出语音导航"))
        self.assertFalse(is_stop_command("去护士站"))

    def test_pose_and_target_waypoints(self):
        nurse = self.registry.get("nurse_station")
        self.assertEqual(destination_waypoint(nurse, (0.0, 0.0)), (4.0, 1.8))

        water = self.registry.get("water_dispenser")
        self.assertFalse(water.vlm_enabled)
        self.assertEqual(destination_waypoint(water, (0.0, 0.0)), water.pose)

        west_stairs = self.registry.get("west_stairs")
        self.assertEqual(destination_waypoint(west_stairs, (0.0, 0.0)), (-39.5, 6.5))

        corridor_end_door = self.registry.get("corridor_end_door")
        self.assertEqual(
            destination_waypoint(corridor_end_door, (0.0, 0.0)),
            (20.5, 5.5),
        )

    def test_stair_vlm_prompt_requests_complete_step_region(self):
        stairs = self.registry.get("left_stairs")
        self.assertIn("完整楼梯", stairs.vlm_instruction)
        self.assertIn("最下面一级台阶", stairs.vlm_instruction)
        self.assertIn("不要框左侧空墙", stairs.vlm_instruction)


class DestinationValidationTest(unittest.TestCase):
    def write_config(self, config):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        path = Path(self.temp_dir.name) / "destinations.yaml"
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, allow_unicode=True)
        return path

    def test_duplicate_alias_is_rejected(self):
        path = self.write_config(
            {
                "schema_version": 1,
                "destinations": [
                    {
                        "id": "a",
                        "label": "A",
                        "aliases": ["前台"],
                        "kind": "pose",
                        "pose": [0.0, 0.0],
                    },
                    {
                        "id": "b",
                        "label": "B",
                        "aliases": ["前台"],
                        "kind": "pose",
                        "pose": [1.0, 1.0],
                    },
                ],
            }
        )
        with self.assertRaisesRegex(ValueError, "别名冲突"):
            load_destinations(path)

    def test_invalid_target_standoff_is_rejected(self):
        path = self.write_config(
            {
                "schema_version": 1,
                "destinations": [
                    {
                        "id": "a",
                        "label": "A",
                        "aliases": ["箱子"],
                        "kind": "target",
                        "color": "green",
                        "target": [1.0, 2.0, 0.4],
                        "standoff": 0.0,
                    }
                ],
            }
        )
        with self.assertRaisesRegex(ValueError, "standoff"):
            load_destinations(path)


class FakePlanner:
    def __init__(self, accepted):
        self.accepted = set(accepted)
        self.calls = []

    def plan(self, occupancy, start, goal, safety_dilation=1):
        self.calls.append((tuple(goal), safety_dilation))
        return [start, goal] if tuple(goal) in self.accepted else []


class DestinationInstancesTest(unittest.TestCase):
    def setUp(self):
        self.registry = DestinationRegistry.from_yaml(
            PROJECT_ROOT / "config/destinations.yaml"
        )

    def test_nearest_instance_is_selected(self):
        stairs = self.registry.get("left_stairs")
        nearest = nearest_instance_to(stairs, (0.0, 0.0))
        self.assertEqual(nearest.instance_id, "north_hall")
        self.assertEqual(destination_waypoint(stairs, (0.0, 0.0)), nearest.approach)

    def test_nearest_reachable_instance_skips_unreachable(self):
        vending = self.registry.get("vending_machine")
        planner = FakePlanner({tuple(vending.instances[1].approach)})
        instance, path = select_nearest_reachable_instance(
            vending,
            (0.0, 0.0),
            planner=planner,
            grid=object(),
            safety_dilation=8,
        )
        self.assertEqual(instance.instance_id, "west_hall")
        self.assertTrue(path)
        self.assertEqual(len(planner.calls), 2)

    def test_explicit_ward_instance_overrides_nearest(self):
        ward = self.registry.get("ward")
        preferred = ward.instances[2]
        planner = FakePlanner({tuple(preferred.approach)})
        instance, path = select_nearest_reachable_instance(
            ward,
            (0.0, 0.0),
            planner=planner,
            grid=object(),
            safety_dilation=6,
            preferred_instance=preferred,
        )
        self.assertEqual(instance.instance_id, "ward_3")
        self.assertTrue(path)
        self.assertEqual(len(planner.calls), 1)


if __name__ == "__main__":
    unittest.main()
