#!/usr/bin/env python3
"""在真实医院 occupancy grid 上验证 A* 路径规划。"""

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/k/vlm-dog/src")
from vlm_dog.navigation.global_planner import AStarPlanner

MAP_DIR = "/home/k/vlm-dog/output/stage5"


def largest_free_component(grid):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((grid == 0).astype(np.uint8), 8)
    if count <= 1:
        raise RuntimeError("地图没有自由空间")
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def main():
    grid = np.load(f"{MAP_DIR}/hospital_grid.npy")
    with open(f"{MAP_DIR}/hospital_grid_meta.json") as file:
        meta = json.load(file)

    resolution = float(meta["resolution"])
    origin = (float(meta["min_x"]), float(meta["min_y"]))
    component = largest_free_component(grid)
    distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    start_row, start_col = np.unravel_index(int(np.argmax(distance)), distance.shape)

    rows, cols = np.where(component)
    distances = np.hypot((cols - start_col) * resolution, (rows - start_row) * resolution)
    candidates = np.argsort(distances)[::-1]

    planner = AStarPlanner(
        grid_resolution=resolution,
        heuristic_weight=1.2,
        origin=origin,
    )
    start = (
        origin[0] + (start_col + 0.5) * resolution,
        origin[1] + (start_row + 0.5) * resolution,
    )

    path = []
    goal = None
    for index in candidates[:: max(1, len(candidates) // 200)]:
        goal = (
            origin[0] + (cols[index] + 0.5) * resolution,
            origin[1] + (rows[index] + 0.5) * resolution,
        )
        path = planner.plan(grid, start, goal, safety_dilation=0)
        if path:
            break

    if not path:
        raise RuntimeError("真实医院地图上 A* 未找到路径")

    length = sum(
        np.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        for i in range(1, len(path))
    )
    print(f"[A*] 起点={start}, 终点={goal}")
    print(f"[A*] 路径点={len(path)}, 长度={length:.2f}m")

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(16, 10))
    axis.imshow(
        grid,
        origin="lower",
        cmap="gray_r",
        extent=[meta["min_x"], meta["max_x"], meta["min_y"], meta["max_y"]],
        interpolation="nearest",
    )
    px, py = zip(*path)
    axis.plot(px, py, color="tab:blue", linewidth=2, label="A* path")
    axis.plot(*start, "go", markersize=8, label="Start")
    axis.plot(*goal, "r*", markersize=12, label="Goal")
    axis.set_title(f"Hospital A* path ({length:.1f} m)")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(f"{MAP_DIR}/hospital_navigation_test.png", dpi=150)
    print(f"[输出] {MAP_DIR}/hospital_navigation_test.png")


if __name__ == "__main__":
    main()
