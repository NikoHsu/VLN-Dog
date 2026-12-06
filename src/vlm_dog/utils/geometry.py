"""几何工具：像素 → 方向判断、相机坐标 → 世界坐标。

VLM 只负责语义（"红色箱子"），不输出 left/right。
方向由目标像素在图像中的位置计算得出。
"""

from typing import Tuple


def pixel_to_direction(px: int, img_width: int, margin: float = 0.2) -> str:
    """根据像素 x 坐标判断目标在画面中的方向。

    Args:
        px: 目标像素列坐标
        img_width: 图像宽度
        margin: 左右判定的边界比例（默认 20%）

    Returns:
        "left" / "forward" / "right"
    """
    ratio = px / img_width
    if ratio < margin:
        return "left"
    elif ratio > 1.0 - margin:
        return "right"
    else:
        return "forward"


def pixel_to_3d(
    px: int, py: int,
    depth: float,
    fx: float, fy: float,
    cx: float, cy: float,
) -> Tuple[float, float, float]:
    """像素坐标 + 深度 → 相机 3D 坐标。"""
    Z = max(depth, 0.1)
    X = (px - cx) * Z / fx
    Y = (py - cy) * Z / fy
    return X, Y, Z


def locate_target_from_depth(
    depth: "np.ndarray",
    roi_x: range,
    roi_y: range,
    fx: float, fy: float,
    cx: float, cy: float,
) -> dict:
    """在深度图 ROI 中定位目标，返回像素坐标 + 3D 坐标 + 方向。"""
    import numpy as np

    depth_roi = depth[roi_y.start:roi_y.stop, roi_x.start:roi_x.stop]
    valid = (depth_roi > 0.1) & np.isfinite(depth_roi)

    if not valid.any():
        return {"pixel": None, "camera_3d": None, "direction": "forward"}

    penalty = (1 - valid.astype(float)) * 1e9
    min_idx = np.unravel_index(np.argmin(depth_roi + penalty), depth_roi.shape)
    best_y, best_x = min_idx
    best_depth = depth_roi[best_y, best_x]

    px = best_x + roi_x.start
    py = best_y + roi_y.start
    X, Y, Z = pixel_to_3d(px, py, best_depth, fx, fy, cx, cy)
    direction = pixel_to_direction(px, depth.shape[1])

    return {
        "pixel": (px, py),
        "camera_3d": (X, Y, Z),
        "direction": direction,
        "depth": Z,
        "depth_median": float(np.median(depth_roi[valid])),
    }
