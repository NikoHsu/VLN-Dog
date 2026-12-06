"""Hybrid A* 路径规划器（模块 5 增强）。

在 (x, y, θ) 连续状态空间搜索，输出带朝向的路径。
"""

import heapq, math, numpy as np
from typing import List, Optional, Tuple


class HybridAStarPlanner:
    """Hybrid A* — 考虑简单运动学约束的路径规划。

    Args:
        grid_resolution: 栅格分辨率 (m)
        angular_resolution: 朝向离散化间隔 (rad)
        step_length: 单步前进距离 (m)
        steering_angles: 可选转向角集合 (rad)，默认 (直行, 左转, 右转)
        heuristic_weight: 启发式权重
    """

    def __init__(
        self,
        grid_resolution: float = 0.1,
        angular_resolution: float = 0.3,
        step_length: float = 0.5,
        steering_angles: Tuple[float, ...] = (-0.5, 0.0, 0.5),
        heuristic_weight: float = 1.2,
        min_distance_to_goal: float = 0.3,
        min_yaw_diff: float = 0.3,
        origin: Tuple[float, float] = (0.0, 0.0),
    ):
        self.res = grid_resolution
        self.a_res = angular_resolution
        self.step = step_length
        self.steering = steering_angles
        self.hw = heuristic_weight
        self.min_dist = min_distance_to_goal
        self.min_yaw = min_yaw_diff
        self.origin = origin
        self._na = int(2 * math.pi / angular_resolution)

    def plan(
        self,
        occupancy: np.ndarray,
        start_pose: Tuple[float, float, float],
        goal_pose: Tuple[float, float, float],
    ) -> List[Tuple[float, float, float]]:
        """搜索带朝向路径。

        Returns:
            [(x, y, yaw), ...] 世界坐标路径（含朝向），空列表表示无解。
        """
        from scipy.ndimage import binary_dilation
        self._grid = binary_dilation(occupancy, iterations=2).astype(np.uint8)

        si, sj = self._ij(start_pose[0], start_pose[1])
        gi, gj = self._ij(goal_pose[0], goal_pose[1])
        if not self._free(si, sj) or not self._free(gi, gj):
            return []

        sh = self._hdis(start_pose[2]); gh = self._hdis(goal_pose[2])
        start = (si, sj, sh); goal = (gi, gj, gh)

        open_set = [(self._heuristic(start, goal), si, sj, sh)]
        came_from = {start: None}
        g_score = {start: 0.0}
        closed = set()

        while open_set:
            _, ci, cj, ch = heapq.heappop(open_set)
            cur = (ci, cj, ch)
            if cur in closed: continue
            closed.add(cur)

            wx, wy = self._xy(ci, cj)
            if (math.hypot(wx - goal_pose[0], wy - goal_pose[1]) < self.min_dist
                    and abs(self._yaw(ch) - goal_pose[2]) < self.min_yaw):
                return self._rebuild(came_from, cur, start_pose)

            yaw = self._yaw(ch)
            for steer in self.steering:
                ny = yaw + steer
                nx = wx + self.step * math.cos(ny)
                ny2 = wy + self.step * math.sin(ny)
                if not self._line_free(wx, wy, nx, ny2): continue
                ni, nj = self._ij(nx, ny2)
                nh = self._hdis(ny)
                nb = (ni, nj, nh)
                if nb in closed: continue
                t = g_score[cur] + self.step
                if t < g_score.get(nb, float("inf")):
                    came_from[nb] = cur; g_score[nb] = t
                    f = t + self.hw * self._heuristic(nb, goal)
                    heapq.heappush(open_set, (f, ni, nj, nh))
        return []

    def _ij(self, x, y): return int((y - self.origin[1]) / self.res), int((x - self.origin[0]) / self.res)
    def _xy(self, i, j): return self.origin[0] + (j + 0.5) * self.res, self.origin[1] + (i + 0.5) * self.res
    def _free(self, i, j):
        h, w = self._grid.shape
        return 0 <= i < h and 0 <= j < w and self._grid[i, j] == 0

    def _hdis(self, yaw): return int((yaw % (2 * math.pi)) / self.a_res) % self._na
    def _yaw(self, h): return h * self.a_res

    def _line_free(self, x1, y1, x2, y2):
        d = math.hypot(x2 - x1, y2 - y1)
        for k in range(max(1, int(d / (self.res * 0.5))) + 1):
            t = k / max(k, 1)
            i, j = self._ij(x1 + t * (x2 - x1), y1 + t * (y2 - y1))
            if not self._free(i, j): return False
        return True

    def _heuristic(self, n, g):
        wx, wy = self._xy(n[0], n[1])
        gx, gy = self._xy(g[0], g[1])
        d = math.hypot(wx - gx, wy - gy)
        dy = abs(self._yaw(n[2]) - self._yaw(g[2]))
        return d + 0.2 * min(dy, 2 * math.pi - dy)

    def _rebuild(self, came_from, cur, start):
        path = []; node = cur
        while node is not None:
            wx, wy = self._xy(node[0], node[1])
            path.append((wx, wy, self._yaw(node[2])))
            node = came_from.get(node)
        path.reverse()
        if path: path[0] = start
        return path
