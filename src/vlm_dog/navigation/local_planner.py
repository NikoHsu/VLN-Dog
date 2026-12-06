"""DWA (Dynamic Window Approach) 局部规划器（模块 5）。

含栅格碰撞检测，可接入 occupancy grid 做实时避障。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np


@dataclass
class DWAParams:
    predict_time: float = 2.0
    dt: float = 0.1
    max_linear_vel: float = 1.0
    max_reverse_vel: float = 0.3
    max_reverse_goal_distance: float = 2.0
    turn_in_place_angle: float = 0.6
    turn_linear_vel: float = 0.2
    max_angular_vel: float = 1.5
    linear_resolution: float = 0.05
    angular_resolution: float = 0.1
    goal_tolerance_pos: float = 0.3
    goal_tolerance_yaw: float = 0.2
    obstacle_safety: float = 0.5
    grid_resolution: float = 0.1
    lookahead: float = 3.0
    alpha_heading: float = 0.8
    alpha_clearance: float = 0.3
    alpha_velocity: float = 0.1
    alpha_reverse: float = 0.2


class DWAPlanner:
    """DWA 局部规划器（含栅格碰撞检测）。"""

    def __init__(self, params: Optional[DWAParams] = None):
        self.params = params or DWAParams()
        self._grid: Optional[np.ndarray] = None
        self._origin = (0.0, 0.0)
        self._collision_cache: Optional[np.ndarray] = None
        self._clearance_cache: Optional[np.ndarray] = None

    def set_occupancy_grid(self, grid: np.ndarray, origin: Tuple[float, float] = (0.0, 0.0)):
        """设置障碍物栅格地图。0=空闲, 1=障碍物。"""
        self._grid = grid
        self._origin = origin
        # 碰撞和安全距离只依赖静态地图；逐格缓存，避免每条候选轨迹重复扫描。
        self._collision_cache = np.full(grid.shape, -1, dtype=np.int8)
        self._clearance_cache = np.full(grid.shape, np.nan, dtype=np.float32)

    def step(
        self,
        global_path: List[Tuple[float, float]],
        robot_pose: Tuple[float, float, float],
        depth_map: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        p = self.params
        x, y, yaw = robot_pose
        goal = self._nearest_on_path(global_path, (x, y), lookahead=p.lookahead)

        best_score = -float("inf")
        best_v, best_w = 0.0, 0.0

        forward_velocities = np.arange(
            0, p.max_linear_vel + p.linear_resolution, p.linear_resolution
        )
        reverse_velocities = np.arange(
            -p.max_reverse_vel, 0, max(p.linear_resolution * 2.0, 0.01)
        )
        goal_distance = (
            float(np.hypot(global_path[-1][0] - x, global_path[-1][1] - y))
            if global_path
            else 0.0
        )
        heading_error = abs(
            math.remainder(math.atan2(goal[1] - y, goal[0] - x) - yaw, 2.0 * math.pi)
        )
        velocities = forward_velocities
        if goal_distance <= p.max_reverse_goal_distance:
            velocities = np.concatenate((reverse_velocities, forward_velocities))
        elif heading_error > p.turn_in_place_angle:
            heading_delta = math.remainder(
                math.atan2(goal[1] - y, goal[0] - x) - yaw,
                2.0 * math.pi,
            )
            turn_v = min(p.turn_linear_vel, p.max_linear_vel)
            turn_w = math.copysign(p.max_angular_vel, heading_delta)
            if not self._collision(self._predict(x, y, yaw, turn_v, turn_w)):
                return turn_v, turn_w
        for v in velocities:
            for w in np.arange(-p.max_angular_vel, p.max_angular_vel + p.angular_resolution, p.angular_resolution):
                traj = self._predict(x, y, yaw, v, w)
                if self._collision(traj): continue
                h = self._heading(traj[-1], goal, reverse=v < 0.0)
                c = self._clearance(traj)
                s = (
                    p.alpha_heading * h
                    + p.alpha_clearance * c
                    + p.alpha_velocity * abs(v) / p.max_linear_vel
                    - (p.alpha_reverse if v < 0.0 else 0.0)
                )
                if s > best_score:
                    best_score, best_v, best_w = s, v, w
        return best_v, best_w

    def _predict(self, x, y, yaw, v, w):
        traj = [(x, y, yaw)]
        for _ in range(int(self.params.predict_time / self.params.dt)):
            x += v * np.cos(yaw) * self.params.dt
            y += v * np.sin(yaw) * self.params.dt
            yaw += w * self.params.dt
            traj.append((x, y, yaw))
        return traj

    def _collision(self, traj):
        if self._grid is None: return False
        for x, y, _ in traj:
            i = int((y - self._origin[1]) / self.params.grid_resolution)
            j = int((x - self._origin[0]) / self.params.grid_resolution)
            if self._collision_at(i, j):
                return True
        return False

    def _collision_at(self, i, j):
        p = self.params
        s = int(p.obstacle_safety / p.grid_resolution)
        h, w = self._grid.shape
        if 0 <= i < h and 0 <= j < w:
            cached = self._collision_cache[i, j]
            if cached >= 0:
                return bool(cached)
        i0, i1 = max(0, i-s), min(h, i+s+1)
        j0, j1 = max(0, j-s), min(w, j+s+1)
        collided = bool(self._grid[i0:i1, j0:j1].any())
        if 0 <= i < h and 0 <= j < w:
            self._collision_cache[i, j] = int(collided)
        return collided

    def _heading(self, pose, goal, reverse=False):
        dx, dy = goal[0]-pose[0], goal[1]-pose[1]
        heading_offset = np.pi if reverse else 0.0
        return np.cos(np.arctan2(dy,dx) - pose[2] - heading_offset)

    def _clearance(self, traj):
        if self._grid is None: return 1.0
        best = 0.0
        for x, y, _ in traj:
            i = int((y - self._origin[1]) / self.params.grid_resolution)
            j = int((x - self._origin[0]) / self.params.grid_resolution)
            best = max(best, self._clearance_at(i, j))
        return 1.0 - best

    def _clearance_at(self, i, j):
        p = self.params
        h, w = self._grid.shape
        if 0 <= i < h and 0 <= j < w:
            cached = self._clearance_cache[i, j]
            if np.isfinite(cached):
                return float(cached)
        i0, i1 = max(0, i-10), min(h, i+11)
        j0, j1 = max(0, j-10), min(w, j+11)
        patch = self._grid[i0:i1, j0:j1]
        ratio = 0.0
        if patch.any():
            obs_y, obs_x = np.where(patch)
            dists = np.hypot(obs_y - (i - i0), obs_x - (j - j0)) * p.grid_resolution
            ratio = float((1.0 / (1 + dists)).max())
        if 0 <= i < h and 0 <= j < w:
            self._clearance_cache[i, j] = ratio
        return ratio

    @staticmethod
    def _nearest_on_path(path, pos, lookahead):
        """返回最近路径点前方的跟踪目标，避免长路径始终看向终点。"""
        if not path:
            return pos

        distances = [np.hypot(pt[0] - pos[0], pt[1] - pos[1]) for pt in path]
        nearest = int(np.argmin(distances))

        # lookahead 是沿路径的累计距离，不是机器人与路径点的直线距离。
        # 否则机器人偏离路径超过 lookahead 时，目标会错误地跳回旧路径点。
        traveled = 0.0
        for index in range(nearest + 1, len(path)):
            traveled += np.hypot(
                path[index][0] - path[index - 1][0],
                path[index][1] - path[index - 1][1],
            )
            if traveled >= lookahead:
                return path[index]
        return path[-1]
