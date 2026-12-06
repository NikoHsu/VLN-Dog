#!/usr/bin/env python3
"""从医院 USD 实例几何生成 2D occupancy grid。

做法:
1. 遍历医院根节点下的顶层实例，用 XformCache 将 prototype 网格转到世界坐标。
2. 地板组件的包围盒作为自由区。
3. 在机器人高度范围内做多个水平切片，把墙面和家具的截面投影为障碍。

输出约定: 0=可通行, 1=障碍物, 分辨率 0.1 m/cell。
"""

import argparse
import json
import os
import time

import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

from pxr import Usd, UsdGeom

HOSP = os.environ.get("HOSP_USD", "/home/k/vlm-dog/assets/hospital_local.usda")
OUT = os.environ.get("HOSP_OUT", "/home/k/vlm-dog/output/stage5")
RES = float(os.environ.get("HOSP_RES", "0.1"))
MARGIN = 0.5
SLICE_HEIGHTS = (0.15, 0.35, 0.65, 1.0, 1.4)

SKIP_OBSTACLE_TOKENS = ("GroundPlane", "Roof", "Ceiling", "Light", "Camera", "Navmesh")
DEBUG = os.environ.get("HOSP_DEBUG") == "1"


def matrix_to_numpy(matrix):
    return np.array([[float(matrix[row][col]) for col in range(4)] for row in range(4)])


def transform_points(points, matrix):
    points_h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (points_h @ matrix)[:, :3]


def mesh_geometry(prim):
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        return None

    points = np.asarray(points, dtype=np.float64)
    triangles = []
    offset = 0
    for count in counts:
        face = indices[offset : offset + count]
        for index in range(1, count - 1):
            triangles.append((face[0], face[index], face[index + 1]))
        offset += count
    if not triangles:
        return None
    return points, np.asarray(triangles, dtype=np.int64)


def prototype_geometry(proto, xform_cache, cache):
    key = str(proto.GetPath())
    if key in cache:
        return cache[key]

    geometries = []
    for prim in Usd.PrimRange(proto):
        if prim.GetTypeName() != "Mesh":
            continue
        geometry = mesh_geometry(prim)
        if geometry is None:
            continue
        points, triangles = geometry
        points = transform_points(points, matrix_to_numpy(xform_cache.GetLocalToWorldTransform(prim)))
        geometries.append((points, triangles))
    cache[key] = geometries
    return geometries


def direct_geometries(prim, xform_cache):
    geometries = []
    for descendant in Usd.PrimRange(prim):
        if descendant.GetTypeName() != "Mesh":
            continue
        geometry = mesh_geometry(descendant)
        if geometry is None:
            continue
        points, triangles = geometry
        points = transform_points(points, matrix_to_numpy(xform_cache.GetLocalToWorldTransform(descendant)))
        geometries.append((points, triangles))
    return geometries


def world_bounds(prim, bbox_cache):
    bound = bbox_cache.ComputeWorldBound(prim).GetRange()
    if bound.IsEmpty():
        return None
    return np.array(bound.GetMin(), dtype=np.float64), np.array(bound.GetMax(), dtype=np.float64)


def world_to_cell(x, y, min_x, min_y, grid_width, grid_height):
    col = int(np.floor((x - min_x) / RES))
    row = int(np.floor((y - min_y) / RES))
    return min(max(col, 0), grid_width - 1), min(max(row, 0), grid_height - 1)


def rasterize_cross_section(vertices, triangles, z, grid, min_x, min_y):
    zs = vertices[triangles, 2]
    crossing = (zs.min(axis=1) < z) & (zs.max(axis=1) > z)
    line_count = 0
    for tri in vertices[triangles[crossing]]:
        intersections = []
        for first, second in ((0, 1), (1, 2), (2, 0)):
            za, zb = tri[first, 2], tri[second, 2]
            if abs(za - zb) < 1e-9 or not (min(za, zb) <= z <= max(za, zb)):
                continue
            ratio = (z - za) / (zb - za)
            point = tri[first] + ratio * (tri[second] - tri[first])
            if not any(np.linalg.norm(point[:2] - other[:2]) < 1e-5 for other in intersections):
                intersections.append(point)
        if len(intersections) < 2:
            continue
        c0, r0 = world_to_cell(intersections[0][0], intersections[0][1], min_x, min_y, grid.shape[1], grid.shape[0])
        c1, r1 = world_to_cell(intersections[1][0], intersections[1][1], min_x, min_y, grid.shape[1], grid.shape[0])
        import cv2

        cv2.line(grid, (c0, r0), (c1, r1), 1, thickness=1, lineType=cv2.LINE_8)
        line_count += 1
    return line_count


def main():
    start_time = time.time()
    stage = Usd.Stage.Open(HOSP)
    if not stage:
        raise RuntimeError(f"无法打开 USD: {HOSP}")

    hospital = stage.GetPrimAtPath("/World/hospital")
    if hospital.IsValid():
        roots = [child for child in hospital.GetChildren() if child.GetName() == "Root"]
        root = roots[0] if roots else hospital
    else:
        root = stage.GetDefaultPrim()

    print(f"[输入] {HOSP}")
    print(f"[根节点] {root.GetPath()}")

    time_code = Usd.TimeCode.Default()
    bbox_cache = UsdGeom.BBoxCache(
        time_code,
        includedPurposes=[UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
    )
    xform_cache = UsdGeom.XformCache(time_code)

    children = [child for child in root.GetChildren() if child.IsActive()]
    floor_bounds = []
    for child in children:
        name = child.GetName()
        if name == "GroundPlane" or "Floor" not in name:
            continue
        bounds = world_bounds(child, bbox_cache)
        if bounds is None:
            continue
        minimum, maximum = bounds
        size = maximum - minimum
        if size[2] < 0.25 and size[0] > 0.05 and size[1] > 0.05:
            floor_bounds.append((minimum, maximum))

    if not floor_bounds:
        raise RuntimeError("没有找到有效地板，无法确定地图范围")

    floor_z = float(np.median([(minimum[2] + maximum[2]) * 0.5 for minimum, maximum in floor_bounds]))
    min_x = min(bounds[0][0] for bounds in floor_bounds) - MARGIN
    min_y = min(bounds[0][1] for bounds in floor_bounds) - MARGIN
    max_x = max(bounds[1][0] for bounds in floor_bounds) + MARGIN
    max_y = max(bounds[1][1] for bounds in floor_bounds) + MARGIN

    grid_width = int(np.ceil((max_x - min_x) / RES))
    grid_height = int(np.ceil((max_y - min_y) / RES))
    floor_mask = np.zeros((grid_height, grid_width), dtype=np.uint8)
    obstacle_mask = np.zeros((grid_height, grid_width), dtype=np.uint8)

    import cv2

    for minimum, maximum in floor_bounds:
        c0, r0 = world_to_cell(minimum[0], minimum[1], min_x, min_y, grid_width, grid_height)
        c1, r1 = world_to_cell(maximum[0], maximum[1], min_x, min_y, grid_width, grid_height)
        cv2.rectangle(floor_mask, (c0, r0), (c1, r1), 1, thickness=-1)

    proto_cache = {}
    instance_count = 0
    mesh_count = 0
    triangle_count = 0
    line_count = 0
    debug_count = 0

    for child in children:
        name = child.GetName()
        if any(token in name for token in SKIP_OBSTACLE_TOKENS):
            continue
        if "Floor" in name:
            continue

        if child.IsInstance():
            proto = child.GetPrototype()
            geometries = prototype_geometry(proto, xform_cache, proto_cache)
            instance_matrix = matrix_to_numpy(xform_cache.GetLocalToWorldTransform(child))
            for points, triangles in geometries:
                points = transform_points(points, instance_matrix)
                if DEBUG and ("Wall" in name or "Floor" in name) and debug_count < 8:
                    child_bounds = world_bounds(child, bbox_cache)
                    mesh_min = points.min(axis=0)
                    mesh_max = points.max(axis=0)
                    print(
                        f"[调试] {child.GetPath()} bbox={child_bounds[0]}..{child_bounds[1]} "
                        f"mesh={mesh_min}..{mesh_max}"
                    )
                    debug_count += 1
                mesh_count += 1
                triangle_count += len(triangles)
                for z in SLICE_HEIGHTS:
                    line_count += rasterize_cross_section(
                        points, triangles, floor_z + z, obstacle_mask, min_x, min_y
                    )
            instance_count += 1
        else:
            for points, triangles in direct_geometries(child, xform_cache):
                mesh_count += 1
                triangle_count += len(triangles)
                for z in SLICE_HEIGHTS:
                    line_count += rasterize_cross_section(
                        points, triangles, floor_z + z, obstacle_mask, min_x, min_y
                    )

    obstacle_mask = cv2.dilate(obstacle_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    grid = np.where(obstacle_mask > 0, 1, np.where(floor_mask > 0, 0, 1)).astype(np.uint8)

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/hospital_grid.npy", grid)
    meta = {
        "source": HOSP,
        "min_x": float(min_x),
        "min_y": float(min_y),
        "max_x": float(max_x),
        "max_y": float(max_y),
        "resolution": RES,
        "floor_z": floor_z,
        "shape": [int(grid_height), int(grid_width)],
        "floor_components": len(floor_bounds),
        "instances": instance_count,
        "meshes": mesh_count,
        "triangles": triangle_count,
        "section_segments": line_count,
        "free_cells": int((grid == 0).sum()),
        "obstacle_cells": int((obstacle_mask > 0).sum()),
        "elapsed_s": round(time.time() - start_time, 2),
    }
    with open(f"{OUT}/hospital_grid_meta.json", "w") as file:
        json.dump(meta, file, indent=2)

    print(
        f"[地图] {grid_width}x{grid_height}, {max_x - min_x:.1f}m x {max_y - min_y:.1f}m, "
        f"障碍={grid.mean():.1%}"
    )
    print(
        f"[几何] 实例={instance_count}, 网格={mesh_count}, 三角面={triangle_count}, "
        f"切片线段={line_count}, 耗时={meta['elapsed_s']}s"
    )
    print(f"[输出] {OUT}/hospital_grid.npy")

    try:
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(16, 10))
        axis.imshow(
            grid,
            origin="lower",
            cmap="gray_r",
            extent=[min_x, max_x, min_y, max_y],
            interpolation="nearest",
        )
        axis.set_title(f"Hospital occupancy grid ({max_x - min_x:.1f}m x {max_y - min_y:.1f}m)")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        figure.tight_layout()
        figure.savefig(f"{OUT}/hospital_grid.png", dpi=150)
        print(f"[输出] {OUT}/hospital_grid.png")

        debug_image = np.ones((grid_height, grid_width, 3), dtype=np.float32)
        debug_image[floor_mask == 0] = (0.55, 0.55, 0.55)
        debug_image[obstacle_mask > 0] = (0.85, 0.05, 0.05)
        figure, axis = plt.subplots(figsize=(16, 10))
        axis.imshow(
            debug_image,
            origin="lower",
            extent=[min_x, max_x, min_y, max_y],
            interpolation="nearest",
        )
        axis.set_title("Floor (white) / Obstacles (red) / Unknown (gray)")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        figure.tight_layout()
        figure.savefig(f"{OUT}/hospital_grid_debug.png", dpi=150)
        print(f"[输出] {OUT}/hospital_grid_debug.png")
    except Exception as error:
        print(f"[可视化跳过] {error}")

    sim_app.close()


if __name__ == "__main__":
    main()
