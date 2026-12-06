import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.perception.localization import (
    bbox_is_reliable,
    _dominant_depth_center,
    camera_to_world,
    is_registered_target_match,
    locate_target_from_bbox,
    normalize_bbox,
    standoff_point,
)


class NormalizeBboxTest(unittest.TestCase):
    def test_normalized_bbox_is_scaled_to_pixels(self):
        self.assertEqual(normalize_bbox([0.1, 0.2, 0.8, 0.9], 100, 50), (10, 10, 80, 45))

    def test_reversed_bbox_is_sorted_and_clamped(self):
        self.assertEqual(normalize_bbox([120, 60, -5, -2], 100, 50), (0, 0, 100, 50))

    def test_invalid_or_tiny_bbox_is_rejected(self):
        self.assertIsNone(normalize_bbox([10, 10, 11, 11], 100, 100))
        self.assertIsNone(normalize_bbox([float("nan"), 1, 2, 3], 100, 100))
        self.assertIsNone(normalize_bbox([1, 2, 3], 100, 100))


class BboxReliabilityTest(unittest.TestCase):
    def test_centered_reasonable_bbox_is_reliable(self):
        self.assertTrue(bbox_is_reliable([53, 149, 138, 276], 640, 480))

    def test_edge_touching_or_thin_bbox_is_rejected(self):
        self.assertFalse(bbox_is_reliable([0, 0, 59, 476], 640, 480))
        self.assertFalse(bbox_is_reliable([600, 100, 640, 300], 640, 480))
        self.assertFalse(bbox_is_reliable([100, 100, 108, 300], 640, 480))

    def test_registered_target_match_rejects_wrong_room(self):
        expected = (-11.583, 12.463)
        self.assertFalse(
            is_registered_target_match((5.03, 3.55), expected, max_error_m=3.0)
        )
        self.assertTrue(
            is_registered_target_match((-11.0, 12.1), expected, max_error_m=3.0)
        )

    def test_registered_target_match_rejects_invalid_threshold(self):
        with self.assertRaises(ValueError):
            is_registered_target_match((0.0, 0.0), (0.0, 0.0), max_error_m=0.0)


class DominantDepthTest(unittest.TestCase):
    def test_majority_surface_wins_over_sparse_occluder(self):
        depths = np.concatenate((np.full(20, 1.0), np.full(100, 8.0)))
        self.assertAlmostEqual(_dominant_depth_center(depths), 8.0)

    def test_empty_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            _dominant_depth_center(np.array([]))


class LocateTargetTest(unittest.TestCase):
    def test_pixel_mask_uses_main_cluster_and_ignores_occlusion(self):
        depth = np.zeros((100, 120), dtype=np.float32)
        mask = np.zeros((100, 120), dtype=bool)

        depth[30:70, 40:80] = 8.0
        mask[30:70, 40:80] = True
        depth[15:20, 15:25] = 1.0
        mask[15:20, 15:25] = True

        intrinsic = np.array(
            [[100.0, 0.0, 60.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
        )
        result = locate_target_from_bbox(
            depth,
            [10, 10, 100, 90],
            intrinsic,
            pixel_mask=mask,
        )

        self.assertTrue(result["valid"])
        self.assertEqual(result["depth_source"], "mask_cluster")
        self.assertAlmostEqual(result["depth"], 8.0, places=4)
        self.assertAlmostEqual(result["camera_3d"][0], -0.04, places=4)
        self.assertAlmostEqual(result["camera_3d"][1], -0.04, places=4)
        self.assertAlmostEqual(result["camera_3d"][2], 8.0, places=4)

    def test_mismatched_pixel_mask_is_rejected(self):
        depth = np.ones((20, 30), dtype=np.float32)
        result = locate_target_from_bbox(
            depth,
            [1, 1, 20, 15],
            np.eye(3),
            pixel_mask=np.ones((10, 10), dtype=bool),
        )
        self.assertFalse(result["valid"])
        self.assertIn("尺寸", result["reason"])

    def test_vlm_bbox_center_cluster_rejects_background_and_occluder(self):
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[20:80, 20:80] = 12.0
        depth[35:75, 40:70] = 8.0
        depth[40:45, 45:50] = 2.0

        intrinsic = np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
        )
        result = locate_target_from_bbox(depth, [10, 10, 90, 90], intrinsic)

        self.assertTrue(result["valid"])
        self.assertEqual(result["depth_source"], "bbox_cluster")
        self.assertAlmostEqual(result["depth"], 8.0, places=4)
        self.assertGreater(result["valid_pixels"], 500)


class CameraTransformTest(unittest.TestCase):
    def test_identity_rotation_only_adds_translation(self):
        world = camera_to_world((1.0, 2.0, 3.0), (10.0, 20.0, 30.0), (1.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(world, (11.0, 22.0, 33.0), atol=1e-9)

    def test_yaw_90_degrees_rotates_x_to_y(self):
        half_angle = np.pi / 4.0
        quaternion = (np.cos(half_angle), 0.0, 0.0, np.sin(half_angle))
        world = camera_to_world((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), quaternion)
        np.testing.assert_allclose(world, (0.0, 1.0, 0.0), atol=1e-9)


class StandoffTest(unittest.TestCase):
    def test_standoff_stays_on_robot_target_line(self):
        goal = standoff_point((10.0, 0.0), (0.0, 0.0), 1.0)
        np.testing.assert_allclose(goal, (9.0, 0.0), atol=1e-9)

    def test_robot_at_target_returns_target(self):
        goal = standoff_point((3.0, 4.0), (3.0, 4.0), 1.0)
        self.assertEqual(goal, (3.0, 4.0))


if __name__ == "__main__":
    unittest.main()
