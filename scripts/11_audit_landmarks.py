#!/usr/bin/env python3
"""审计固定地标实例的可达性和停靠点安全性。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vlm_dog.navigation.global_planner import AStarPlanner
from vlm_dog.control.robot_profiles import get_robot_profile
from vlm_dog.tasks.destinations import (
    DestinationRegistry,
    destination_waypoint,
    nearest_instance_to,
)


def parse_args():
    parser = argparse.ArgumentParser(description="地标实例可达性审计")
    parser.add_argument("--destinations", type=Path, default=PROJECT_ROOT / "config/destinations.yaml")
    parser.add_argument("--navigation", type=Path, default=PROJECT_ROOT / "config/navigation.yaml")
    parser.add_argument("--robot-config", type=Path, default=PROJECT_ROOT / "config/robots.yaml")
    parser.add_argument("--robot", default="spot")
    parser.add_argument("--safety-dilation", type=int, default=None)
    parser.add_argument("--map", type=Path, default=PROJECT_ROOT / "output/stage5/hospital_grid.npy")
    parser.add_argument("--metadata", type=Path, default=PROJECT_ROOT / "output/stage5/hospital_grid_meta.json")
    parser.add_argument("--start", nargs=2, type=float, action="append", default=[])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output/stage7/landmark_audit.json")
    return parser.parse_args()


def path_length(path):
    return sum(
        math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        for i in range(1, len(path))
    )


def main():
    args = parse_args()
    with args.navigation.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)["navigation"]
    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    grid = np.load(args.map)
    resolution = float(config["map"]["resolution"])
    origin = (float(meta["min_x"]), float(meta["min_y"]))
    clearance = distance_transform_edt(grid == 0) * resolution
    safety_dilation = (
        args.safety_dilation
        if args.safety_dilation is not None
        else get_robot_profile(args.robot_config, args.robot).safety_dilation_cells
    )
    planner = AStarPlanner(
        grid_resolution=resolution,
        heuristic_weight=float(config["global"]["heuristic_weight"]),
        min_distance_to_goal=float(config["global"]["min_distance_to_goal"]),
        origin=origin,
    )
    starts = [tuple(value) for value in args.start] or [(0.0, 0.0)]
    registry = DestinationRegistry.from_yaml(args.destinations)

    records = []
    for destination in registry.destinations:
        if destination.instances:
            instances = [
                {
                    "instance_id": instance.instance_id,
                    "approach": list(instance.approach),
                    "vlm_target": list(instance.vlm_target) if instance.vlm_target else None,
                }
                for instance in destination.instances
            ]
        else:
            instance = nearest_instance_to(destination, starts[0])
            instances = [
                {
                    "instance_id": instance.instance_id if instance else "default",
                    "approach": list(instance.approach)
                    if instance
                    else destination_waypoint(destination, starts[0]),
                    "vlm_target": list(instance.vlm_target)
                    if instance and instance.vlm_target
                    else None,
                }
            ]

        for instance in instances:
            approach = tuple(instance["approach"])
            row = (
                int((approach[1] - origin[1]) / resolution),
                int((approach[0] - origin[0]) / resolution),
            )
            valid_cell = 0 <= row[0] < grid.shape[0] and 0 <= row[1] < grid.shape[1]
            local_clearance = float(clearance[row]) if valid_cell else 0.0
            reaches = {}
            paths = {}
            for start in starts:
                path = planner.plan(
                    grid,
                    start,
                    approach,
                    safety_dilation=safety_dilation,
                )
                reaches[f"{start[0]:.2f},{start[1]:.2f}"] = bool(path)
                paths[f"{start[0]:.2f},{start[1]:.2f}"] = path_length(path) if path else None
            records.append(
                {
                    "id": destination.destination_id,
                    "label": destination.label,
                    "kind": destination.kind,
                    "vlm_enabled": destination.vlm_enabled,
                    "instance_id": instance["instance_id"],
                    "approach": list(approach),
                    "vlm_target": instance["vlm_target"],
                    "clearance_m": round(local_clearance, 3),
                    "reachable": reaches,
                    "path_length_m": paths,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"starts": starts, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"{'landmark':24s} {'instance':18s} {'clear':>6s} {'reachable':>10s} {'path':>8s}"
    )
    for record in records:
        reachable = record["reachable"]
        reachable_text = "yes" if all(reachable.values()) else "no"
        path_values = [value for value in record["path_length_m"].values() if value is not None]
        path_text = f"{min(path_values):.2f}" if path_values else "-"
        print(
            f"{record['label']:24s} {record['instance_id']:18s} "
            f"{record['clearance_m']:6.2f} {reachable_text:>10s} {path_text:>8s}"
        )
    print(f"[输出] {args.output}")


if __name__ == "__main__":
    main()
