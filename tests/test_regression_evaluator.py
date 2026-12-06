import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_PATH = PROJECT_ROOT / "scripts/08_evaluate_regression.py"
SPEC = importlib.util.spec_from_file_location("regression_evaluator", EVALUATOR_PATH)
assert SPEC is not None and SPEC.loader is not None
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


class RegressionEvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.metrics_path = self.root / "metrics.json"
        self.metrics = {
            "success": True,
            "target_color": "red",
            "target_world_truth": [7.0, 1.5, 0.45],
            "decoys": [],
            "localization_error_m": 0.40,
            "final_goal_distance_m": 0.30,
            "raw_grid_collision_steps": 0,
            "min_upright": 0.99,
            "bbox_source": "color_mask",
        }
        self.scenario = {
            "name": "red",
            "target_color": "red",
            "target_truth": [7.0, 1.5, 0.45],
            "decoys": [],
            "metrics": "metrics.json",
        }
        self.thresholds = {
            "localization_error_m_max": 0.6,
            "final_goal_distance_m_max": 0.4,
            "max_collision_steps": 0,
            "min_upright": 0.95,
            "truth_xy_tolerance_m": 0.001,
            "decoy_xy_tolerance_m": 0.01,
            "expected_bbox_source": "color_mask",
        }
        self.write_metrics()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_metrics(self):
        with self.metrics_path.open("w", encoding="utf-8") as file:
            json.dump(self.metrics, file)

    def test_good_metrics_pass(self):
        result = EVALUATOR.evaluate_scenario(self.scenario, self.thresholds, self.root)
        self.assertTrue(result["passed"])
        self.assertEqual(result["status"], "passed")

    def test_goal_threshold_failure_is_reported(self):
        self.metrics["final_goal_distance_m"] = 0.41
        self.write_metrics()
        result = EVALUATOR.evaluate_scenario(self.scenario, self.thresholds, self.root)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["final_goal_distance"]["passed"])

    def test_wrong_decoy_scene_is_rejected(self):
        self.metrics["decoys"] = [{"position": [9.0, 0.0, 0.45], "color": "blue"}]
        self.write_metrics()
        self.scenario["decoys"] = [{"position": [7.0, -1.5, 0.45], "color": "red"}]
        result = EVALUATOR.evaluate_scenario(self.scenario, self.thresholds, self.root)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["decoys"]["passed"])

    def test_missing_metrics_file_is_rejected(self):
        self.metrics_path.unlink()
        result = EVALUATOR.evaluate_scenario(self.scenario, self.thresholds, self.root)
        self.assertFalse(result["passed"])
        self.assertIn("找不到 metrics", result["errors"][0])


if __name__ == "__main__":
    unittest.main()
