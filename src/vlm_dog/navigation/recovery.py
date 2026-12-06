"""导航进度监控与停靠点重规划辅助。"""

from dataclasses import dataclass
import math
from typing import Any, Sequence

from vlm_dog.perception.localization import standoff_point


@dataclass
class NavigationProgressMonitor:
    """检测机器人是否在给定窗口内持续没有接近目标。"""

    stall_window_steps: int = 50
    min_progress_m: float = 0.10
    best_goal_distance_m: float | None = None
    last_progress_step: int = 0
    stall_events: int = 0
    last_distance_progress_step: int = 0
    last_activity_step: int = 0
    last_heading_rad: float | None = None
    min_rotation_rad: float = 0.05

    def reset(
        self,
        goal_distance_m: float,
        step: int = 0,
        heading_rad: float | None = None,
    ) -> None:
        self.best_goal_distance_m = max(0.0, float(goal_distance_m))
        self.last_progress_step = int(step)
        self.last_distance_progress_step = int(step)
        self.last_activity_step = int(step)
        self.last_heading_rad = heading_rad

    def update(
        self,
        step: int,
        goal_distance_m: float,
        heading_rad: float | None = None,
    ) -> bool:
        distance = float(goal_distance_m)
        if not math.isfinite(distance):
            raise ValueError("goal_distance_m 必须是有限数字")
        if self.stall_window_steps <= 0:
            return False
        if self.best_goal_distance_m is None:
            self.reset(distance, step)
            return False

        if distance <= self.best_goal_distance_m - self.min_progress_m:
            self.best_goal_distance_m = distance
            self.last_progress_step = int(step)
            self.last_distance_progress_step = int(step)
            self.last_activity_step = int(step)
            if heading_rad is not None:
                self.last_heading_rad = float(heading_rad)
            return False

        if heading_rad is not None and math.isfinite(float(heading_rad)):
            heading = float(heading_rad)
            if self.last_heading_rad is not None:
                rotation = abs(math.remainder(heading - self.last_heading_rad, 2.0 * math.pi))
                if rotation >= self.min_rotation_rad:
                    self.last_activity_step = int(step)
            self.last_heading_rad = heading

        no_activity = (
            int(step) - self.last_activity_step >= self.stall_window_steps
        )
        no_distance_progress = (
            int(step) - self.last_distance_progress_step
            >= 2 * self.stall_window_steps
        )
        if not no_activity and not no_distance_progress:
            return False

        self.stall_events += 1
        self.last_progress_step = int(step)
        self.last_distance_progress_step = int(step)
        self.last_activity_step = int(step)
        return True


def recovery_goal_candidates(
    target_xy: Sequence[float],
    robot_xy: Sequence[float],
    base_standoff_m: float,
    attempt: int,
) -> list[tuple[float, float]]:
    """沿目标前方生成带横向偏移的备用停靠点。"""
    if attempt < 1:
        raise ValueError("attempt 必须从 1 开始")
    target_x, target_y = float(target_xy[0]), float(target_xy[1])
    robot_x, robot_y = float(robot_xy[0]), float(robot_xy[1])
    dx, dy = target_x - robot_x, target_y - robot_y
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return []

    unit_x, unit_y = dx / norm, dy / norm
    perpendicular_x, perpendicular_y = -unit_y, unit_x
    distance = max(0.2, float(base_standoff_m) + 0.35 * attempt)
    lateral = 0.60 * attempt
    candidates = []
    for side in (1.0, -1.0):
        candidates.append(
            (
                target_x - unit_x * distance + perpendicular_x * lateral * side,
                target_y - unit_y * distance + perpendicular_y * lateral * side,
            )
        )
    candidates.append((target_x - unit_x * distance, target_y - unit_y * distance))
    return candidates


def plan_recovery_route(
    planner: Any,
    occupancy: Any,
    robot_xy: Sequence[float],
    target_xy: Sequence[float],
    base_standoff_m: float,
    attempt: int,
    safety_dilation: int = 1,
) -> tuple[tuple[float, float] | None, Any | None]:
    """从当前位置尝试备用停靠点，返回第一条可行路径。"""
    for candidate in recovery_goal_candidates(
        target_xy, robot_xy, base_standoff_m, attempt
    ):
        path = planner.plan(
            occupancy,
            (float(robot_xy[0]), float(robot_xy[1])),
            candidate,
            safety_dilation=safety_dilation,
        )
        if path:
            return candidate, path
    return None, None


def plan_target_standoff_route(
    planner: Any,
    occupancy: Any,
    robot_xy: Sequence[float],
    target_xy: Sequence[float],
    base_standoff_m: float,
    safety_dilation: int = 1,
    max_extra_m: float = 3.0,
    step_m: float = 0.3,
) -> tuple[tuple[float, float] | None, Any | None]:
    """沿机器人到目标连线逐步后退，返回第一条可达停靠路线。

    VLM 框住楼梯等大型结构时，深度主簇可能落在结构远端；固定 0.9 m
    停靠点仍会位于楼梯内部。这里保持目标方向不变，只逐步增大停靠距离，
    直到 A* 找到可通行点，不使用预标注坐标替代 VLM 定位。
    """
    if base_standoff_m <= 0.0:
        raise ValueError("base_standoff_m 必须大于 0")
    if max_extra_m < 0.0:
        raise ValueError("max_extra_m 不能小于 0")
    if step_m <= 0.0:
        raise ValueError("step_m 必须大于 0")

    distances = []
    distance = float(base_standoff_m)
    limit = distance + float(max_extra_m)
    while distance < limit - 1e-9:
        distances.append(distance)
        distance += float(step_m)
    distances.append(limit)

    for standoff in distances:
        candidate = standoff_point(target_xy, robot_xy, standoff)
        path = planner.plan(
            occupancy,
            (float(robot_xy[0]), float(robot_xy[1])),
            candidate,
            safety_dilation=safety_dilation,
        )
        if path:
            return candidate, path
    return None, None


def pose_recovery_candidates(
    goal_xy: Sequence[float],
    attempt: int,
) -> list[tuple[float, float]]:
    """在精确任务点附近生成仍处于到达容差内的备用点。"""
    if attempt < 1:
        raise ValueError("attempt 必须从 1 开始")
    goal_x, goal_y = float(goal_xy[0]), float(goal_xy[1])
    offset = min(0.25, 0.12 * attempt)
    return [
        (goal_x + offset, goal_y),
        (goal_x - offset, goal_y),
        (goal_x, goal_y + offset),
        (goal_x, goal_y - offset),
    ]


def plan_pose_recovery_route(
    planner: Any,
    occupancy: Any,
    robot_xy: Sequence[float],
    goal_xy: Sequence[float],
    attempt: int,
    safety_dilation: int = 1,
) -> tuple[tuple[float, float] | None, Any | None]:
    """从当前位置尝试精确任务点附近的备用落点。"""
    for candidate in pose_recovery_candidates(goal_xy, attempt):
        path = planner.plan(
            occupancy,
            (float(robot_xy[0]), float(robot_xy[1])),
            candidate,
            safety_dilation=safety_dilation,
        )
        if path:
            return candidate, path
    return None, None
