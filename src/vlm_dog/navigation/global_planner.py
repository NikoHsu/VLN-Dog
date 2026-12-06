"""A* 全局路径规划器（模块 5）。

在 2D 占用栅格地图上搜索从起点到目标的最短路径。
"""

import heapq
from typing import List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import binary_dilation


class AStarPlanner:
    """A* 栅格路径规划。

    使用方式::

        planner = AStarPlanner(grid_resolution=0.1, heuristic_weight=1.2)
        path = planner.plan(occupancy_grid, start_xy, goal_xy)
    """

    def __init__(
        self,
        grid_resolution: float = 0.1,
        heuristic_weight: float = 1.2,
        min_distance_to_goal: float = 0.3,
        origin: Tuple[float, float] = (0.0, 0.0),
    ):
        self.resolution = grid_resolution
        self.h_weight = heuristic_weight
        self.min_dist = min_distance_to_goal
        self.origin = origin
        self._grid: Optional[np.ndarray] = None

    def plan(
        self,
        occupancy: np.ndarray,
        start: Tuple[float, float],
        goal: Tuple[float, float],
        safety_dilation: int = 1,
    ) -> List[Tuple[float, float]]:
        """搜索路径。

        Args:
            occupancy: (H, W) 0=free, 1=occupied 的占用栅格
            start: 起点世界坐标 (x, y)
            goal: 目标世界坐标 (x, y)
            safety_dilation: 障碍物膨胀半径（栅格数）

        Returns:
            世界坐标路径列表 [(x1,y1), (x2,y2), ...]，若找不到则返回 []
        """
        raw_grid = np.asarray(occupancy)
        si, sj = self._world_to_grid(start)
        gi, gj = self._world_to_grid(goal)
        if not self._raw_valid(raw_grid, si, sj):
            return []
        if not self._raw_valid(raw_grid, gi, gj):
            return []

        self._grid = raw_grid.copy()
        if safety_dilation > 0:
            self._grid = binary_dilation(self._grid, iterations=safety_dilation).astype(np.uint8)
            if self._grid[si, sj] != 0:
                self._carve_start_inflation(raw_grid, si, sj, safety_dilation)

        # 起点/终点合法性检查（起点可能位于障碍膨胀圈，但原始栅格必须空闲）
        if not self._valid(si, sj) or not self._valid(gi, gj):
            return []

        open_set: List[Tuple[float, int, int]] = [(0.0, si, sj)]
        came_from: dict = {}
        g_score = {(si, sj): 0.0}

        # 4 连通 + 4 对角
        neighbors_4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        neighbors_8 = neighbors_4 + [(1, 1), (1, -1), (-1, 1), (-1, -1)]

        while open_set:
            _, ci, cj = heapq.heappop(open_set)

            if np.hypot(ci - gi, cj - gj) * self.resolution < self.min_dist:
                # 重建路径
                return self._reconstruct(came_from, (ci, cj), start)

            for di, dj in neighbors_8:
                ni, nj = ci + di, cj + dj
                if not self._valid(ni, nj):
                    continue
                cost = np.hypot(di, dj)  # 1 or sqrt(2)
                tentative = g_score[(ci, cj)] + cost
                if tentative < g_score.get((ni, nj), float("inf")):
                    came_from[(ni, nj)] = (ci, cj)
                    g_score[(ni, nj)] = tentative
                    f = tentative + self.h_weight * np.hypot(ni - gi, nj - gj)
                    heapq.heappush(open_set, (f, ni, nj))

        return []  # 无路径

    def _world_to_grid(self, xy: Tuple[float, float]) -> Tuple[int, int]:
        """世界坐标 → 栅格索引。"""
        i = int((xy[1] - self.origin[1]) / self.resolution)
        j = int((xy[0] - self.origin[0]) / self.resolution)
        return i, j

    def _grid_to_world(self, ij: Tuple[int, int]) -> Tuple[float, float]:
        """栅格索引 → 世界坐标（单元格中心）。"""
        y = self.origin[1] + (ij[0] + 0.5) * self.resolution
        x = self.origin[0] + (ij[1] + 0.5) * self.resolution
        return x, y

    def _valid(self, i: int, j: int) -> bool:
        h, w = self._grid.shape
        return 0 <= i < h and 0 <= j < w and self._grid[i, j] == 0

    @staticmethod
    def _raw_valid(grid: np.ndarray, i: int, j: int) -> bool:
        h, w = grid.shape
        return 0 <= i < h and 0 <= j < w and grid[i, j] == 0

    def _carve_start_inflation(self, raw_grid, i, j, safety_dilation):
        """机器人已停在膨胀圈内时，清掉起点附近膨胀层但保留真实障碍。"""
        radius = max(1, int(safety_dilation) + 1)
        i0, i1 = max(0, i - radius), min(self._grid.shape[0], i + radius + 1)
        j0, j1 = max(0, j - radius), min(self._grid.shape[1], j + radius + 1)
        yy, xx = np.ogrid[i0:i1, j0:j1]
        disk = (yy - i) ** 2 + (xx - j) ** 2 <= radius**2
        raw_patch = raw_grid[i0:i1, j0:j1]
        inflated_patch = self._grid[i0:i1, j0:j1]
        inflated_patch[disk & (raw_patch == 0)] = 0

    def _reconstruct(
        self, came_from: dict, current: Tuple[int, int], start_xy: Tuple[float, float]
    ) -> List[Tuple[float, float]]:
        """回溯路径。"""
        path = [self._grid_to_world(current)]
        while current in came_from:
            current = came_from[current]
            path.append(self._grid_to_world(current))
        path.reverse()
        # 确保起点是 start_xy
        if path:
            path[0] = start_xy
        return path
