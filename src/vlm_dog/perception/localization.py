"""目标框深度反投影与相机坐标变换（模块 4/7）。"""

from typing import Optional, Sequence, Tuple

import numpy as np


def normalize_bbox(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> Optional[Tuple[int, int, int, int]]:
    """把归一化或像素坐标的 bbox 转成左上/右下像素坐标。"""
    if bbox is None or len(bbox) != 4:
        return None

    values = np.asarray(bbox, dtype=np.float32).reshape(4)
    if not np.isfinite(values).all():
        return None

    if values.max() <= 1.5:
        values = values * np.array(
            [image_width, image_height, image_width, image_height], dtype=np.float32
        )

    x1, y1, x2, y2 = values.tolist()
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    x1 = int(np.clip(np.floor(x1), 0, image_width - 1))
    y1 = int(np.clip(np.floor(y1), 0, image_height - 1))
    x2 = int(np.clip(np.ceil(x2), x1 + 1, image_width))
    y2 = int(np.clip(np.ceil(y2), y1 + 1, image_height))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def bbox_is_reliable(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    edge_margin: int = 2,
    min_size: int = 16,
) -> bool:
    """过滤 VLM 在无颜色目标下常见的贴边、过窄或超大占位框。"""
    pixel_bbox = normalize_bbox(bbox, image_width, image_height)
    if pixel_bbox is None:
        return False
    x1, y1, x2, y2 = pixel_bbox
    width = x2 - x1
    height = y2 - y1
    if width < min_size or height < min_size:
        return False
    if width >= image_width - edge_margin or height >= image_height - edge_margin:
        return False
    if x1 <= edge_margin or y1 <= edge_margin:
        return False
    if x2 >= image_width - edge_margin or y2 >= image_height - edge_margin:
        return False
    return max(width / height, height / width) <= 6.0


def is_registered_target_match(
    candidate_xy: Sequence[float],
    expected_xy: Sequence[float],
    max_error_m: float = 3.0,
) -> bool:
    """视觉候选是否落在已注册实例的合理误差范围内。"""
    if max_error_m <= 0.0:
        raise ValueError("max_error_m 必须大于 0")
    candidate = np.asarray(candidate_xy, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected_xy, dtype=np.float64).reshape(-1)
    if candidate.size < 2 or expected.size < 2:
        return False
    if not np.isfinite(candidate[:2]).all() or not np.isfinite(expected[:2]).all():
        return False
    return (
        float(np.linalg.norm(candidate[:2] - expected[:2]))
        <= float(max_error_m)
    )


def locate_target_from_bbox(
    depth: np.ndarray,
    bbox: Sequence[float],
    intrinsic_matrix: np.ndarray,
    inner_margin: float = 0.30,
    pixel_mask: Optional[np.ndarray] = None,
) -> dict:
    """在目标 bbox 内选择目标表面深度，并反投影为相机 3D 点。

    传入 ``pixel_mask`` 时，只在目标颜色像素中选择深度主簇。这样可以排除
    bbox 内由遮挡物（例如轮椅）贡献的深度像素；没有掩码时只分析 bbox 中央
    区域并选深度主簇，减少边缘背景和少量遮挡像素的影响。
    """
    height, width = depth.shape[:2]
    pixel_bbox = normalize_bbox(bbox, width, height)
    if pixel_bbox is None:
        return {"valid": False, "reason": "目标框无效"}

    x1, y1, x2, y2 = pixel_bbox
    effective_margin = 0.0 if pixel_mask is not None else inner_margin
    margin_x = int((x2 - x1) * effective_margin)
    margin_y = int((y2 - y1) * effective_margin)
    ix1, ix2 = x1 + margin_x, x2 - margin_x
    iy1, iy2 = y1 + margin_y, y2 - margin_y
    if ix2 <= ix1 or iy2 <= iy1:
        return {"valid": False, "reason": "目标框内部区域过小"}

    depth_roi = depth[iy1:iy2, ix1:ix2]
    valid = np.isfinite(depth_roi) & (depth_roi > 0.1)
    if pixel_mask is not None:
        mask = np.asarray(pixel_mask, dtype=bool)
        if mask.shape != depth.shape[:2]:
            return {"valid": False, "reason": "目标像素掩码尺寸与深度图不一致"}
        valid &= mask[iy1:iy2, ix1:ix2]
    if not valid.any():
        reason = "目标颜色像素上没有有效深度" if pixel_mask is not None else "目标框内没有有效深度"
        return {"valid": False, "reason": reason}

    valid_depths = depth_roi[valid]
    surface_depth = _dominant_depth_center(valid_depths)
    depth_tolerance = max(0.08, surface_depth * 0.03)
    if pixel_mask is not None:
        depth_tolerance = max(0.35, depth_tolerance)
    surface_mask = valid & (np.abs(depth_roi - surface_depth) <= depth_tolerance)
    if not surface_mask.any():
        surface_mask = valid

    rows, cols = np.nonzero(surface_mask)
    pixel_x = float(np.median(cols + ix1))
    pixel_y = float(np.median(rows + iy1))
    target_depth = float(np.median(depth_roi[surface_mask]))

    k = np.asarray(intrinsic_matrix, dtype=np.float64).reshape(3, 3)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    camera_x = (pixel_x - cx) * target_depth / fx
    camera_y = (pixel_y - cy) * target_depth / fy

    return {
        "valid": True,
        "bbox_pixels": [int(value) for value in pixel_bbox],
        "pixel": (pixel_x, pixel_y),
        "camera_3d": (camera_x, camera_y, target_depth),
        "depth": target_depth,
        "valid_pixels": int(surface_mask.sum()),
        "depth_source": "mask_cluster" if pixel_mask is not None else "bbox_cluster",
    }


def _dominant_depth_center(depths: np.ndarray, cluster_width: float = 0.4) -> float:
    """返回像素数最多的深度窗口中心，用主簇压过少量遮挡深度。"""
    ordered = np.sort(np.asarray(depths, dtype=np.float64).reshape(-1))
    if ordered.size == 0:
        raise ValueError("深度数组不能为空")

    end = int(np.searchsorted(ordered, ordered[0] + cluster_width, side="right"))
    best_start, best_end = 0, end
    for start in range(1, ordered.size):
        stop = int(np.searchsorted(ordered, ordered[start] + cluster_width, side="right"))
        if stop - start > best_end - best_start:
            best_start, best_end = start, stop
        if stop == ordered.size:
            break
    return float(np.median(ordered[best_start:best_end]))


def camera_to_world(
    camera_point: Sequence[float],
    camera_position: Sequence[float],
    camera_quat_ros: Sequence[float],
) -> Tuple[float, float, float]:
    """把 ROS 光学坐标系下的 3D 点转换到世界坐标。"""
    point = np.asarray(camera_point, dtype=np.float64)
    position = np.asarray(camera_position, dtype=np.float64)
    quat = np.asarray(camera_quat_ros, dtype=np.float64)
    w, x, y, z = quat / np.linalg.norm(quat)

    quat_vector = np.array([x, y, z], dtype=np.float64)
    uv = np.cross(quat_vector, point)
    uuv = np.cross(quat_vector, uv)
    rotated = point + 2.0 * (w * uv + uuv)
    world = rotated + position
    return float(world[0]), float(world[1]), float(world[2])


def standoff_point(
    target_xy: Sequence[float],
    robot_xy: Sequence[float],
    distance: float,
) -> Tuple[float, float]:
    """沿机器人到目标的连线，返回目标前方指定距离处的位置。"""
    target = np.asarray(target_xy, dtype=np.float64)
    robot = np.asarray(robot_xy, dtype=np.float64)
    direction = target - robot
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return float(target[0]), float(target[1])
    goal = target - direction / norm * float(distance)
    return float(goal[0]), float(goal[1])
