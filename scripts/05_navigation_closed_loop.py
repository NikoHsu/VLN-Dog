#!/usr/bin/env python3
"""阶段 5b: 医院真实地图上的 A* + DWA + Go2 运动学闭环。

运行:
    cd /home/k/IsaacLab && CONDA_PREFIX= CONDA_DEFAULT_ENV= \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/05_navigation_closed_loop.py --headless

本阶段直接写入 Go2 底盘位姿，验证“全局规划 -> 局部控制 -> 仿真位姿”的闭环。
腿部 locomotion policy 将在阶段 6 接入。
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

HOSPITAL_USD = str(PROJECT_ROOT / "assets/hospital_local.usda")
DEFAULT_MAP = PROJECT_ROOT / "output/stage5/hospital_grid.npy"
DEFAULT_META = PROJECT_ROOT / "output/stage5/hospital_grid_meta.json"
CONFIG_PATH = PROJECT_ROOT / "config/navigation.yaml"
OUTPUT_DIR = PROJECT_ROOT / "output/stage5"


def parse_args():
    parser = argparse.ArgumentParser(description="医院地图 A* + DWA + Go2 闭环")
    parser.add_argument("--start", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--goal", nargs=2, type=float, default=(9.8, 7.7), metavar=("X", "Y"))
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--settle-steps", type=int, default=100)
    parser.add_argument("--max-zero-steps", type=int, default=20)
    parser.add_argument(
        "--safety-dilation",
        type=int,
        default=None,
        help="A* 障碍膨胀格数；默认读取 config/navigation.yaml",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402

import yaml  # noqa: E402

from vlm_dog.navigation.global_planner import AStarPlanner  # noqa: E402
from vlm_dog.navigation.local_planner import DWAParams, DWAPlanner  # noqa: E402


@configclass
class HospitalNavigationSceneCfg(InteractiveSceneCfg):
    hospital = AssetBaseCfg(
        prim_path="/World/Hospital",
        spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return yaml.safe_load(file)["navigation"]


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_quaternion(yaw):
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def quaternion_to_yaw(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def make_root_pose(x, y, z, yaw, device):
    qw, qx, qy, qz = yaw_to_quaternion(yaw)
    return torch.tensor([[x, y, z, qw, qx, qy, qz]], dtype=torch.float32, device=device)


def make_root_velocity(linear_vel, angular_vel, yaw, device):
    return torch.tensor(
        [[linear_vel * math.cos(yaw), linear_vel * math.sin(yaw), 0.0, 0.0, 0.0, angular_vel]],
        dtype=torch.float32,
        device=device,
    )


def world_to_cell(grid, origin, resolution, x, y):
    row = int(math.floor((y - origin[1]) / resolution))
    col = int(math.floor((x - origin[0]) / resolution))
    if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
        return None
    return row, col


def is_occupied(grid, origin, resolution, x, y):
    cell = world_to_cell(grid, origin, resolution, x, y)
    return cell is None or bool(grid[cell])


def path_length(path):
    return sum(
        math.hypot(path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1])
        for index in range(1, len(path))
    )


def initial_heading(path, start, distance=0.5):
    for point in path:
        if math.hypot(point[0] - start[0], point[1] - start[1]) >= distance:
            return math.atan2(point[1] - start[1], point[0] - start[0])
    end = path[-1]
    return math.atan2(end[1] - start[1], end[0] - start[0])


def write_pose(robot, x, y, z, yaw, linear_vel, angular_vel):
    robot.write_root_pose_to_sim(make_root_pose(x, y, z, yaw, robot.device))
    robot.write_root_velocity_to_sim(
        make_root_velocity(linear_vel, angular_vel, yaw, robot.device)
    )


def measure_pose(robot):
    pose = robot.data.root_pose_w[0]
    position = pose[:3].detach().cpu().numpy()
    yaw = quaternion_to_yaw(pose[3:7].detach().cpu().numpy())
    return float(position[0]), float(position[1]), float(position[2]), float(yaw)


def move_pose(robot, scene, sim, start_pose, end_pose, base_z, linear_vel, angular_vel, substeps):
    start_x, start_y, start_yaw = start_pose
    end_x, end_y, end_yaw = end_pose
    delta_yaw = wrap_angle(end_yaw - start_yaw)

    for index in range(1, substeps + 1):
        blend = index / substeps
        x = start_x + blend * (end_x - start_x)
        y = start_y + blend * (end_y - start_y)
        yaw = start_yaw + blend * delta_yaw
        write_pose(robot, x, y, base_z, yaw, linear_vel, angular_vel)
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())


def save_visualization(grid, meta, global_path, planned_path, actual_path, start, goal, success, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(16, 10))
    axis.imshow(
        grid,
        origin="lower",
        cmap="gray_r",
        extent=[meta["min_x"], meta["max_x"], meta["min_y"], meta["max_y"]],
        interpolation="nearest",
    )
    global_x, global_y = zip(*global_path)
    planned_x, planned_y = zip(*planned_path)
    axis.plot(global_x, global_y, color="tab:blue", linewidth=1.5, alpha=0.7, label="A* path")
    axis.plot(planned_x, planned_y, color="tab:green", linewidth=2.0, label="DWA planned")
    if len(actual_path) > 1:
        actual = np.asarray(actual_path)
        axis.plot(
            actual[:, 0],
            actual[:, 1],
            color="tab:orange",
            linewidth=1.2,
            linestyle="--",
            label="Isaac root pose",
        )
    axis.plot(*start, "go", markersize=8, label="Start")
    axis.plot(*goal, "r*", markersize=12, label="Goal")
    axis.set_title(f"Hospital closed loop ({'success' if success else 'failed'})")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    config = load_config()
    global_config = config["global"]
    local_config = config["local"]

    resolution = float(config["map"]["resolution"])
    grid = np.load(args_cli.map)
    with open(args_cli.metadata, encoding="utf-8") as file:
        meta = json.load(file)
    origin = (float(meta["min_x"]), float(meta["min_y"]))
    start = tuple(float(value) for value in args_cli.start)
    goal = tuple(float(value) for value in args_cli.goal)
    safety_dilation = (
        args_cli.safety_dilation
        if args_cli.safety_dilation is not None
        else int(global_config["safety_dilation"])
    )

    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print("阶段 5b: 医院真实地图 A* + DWA + Isaac 位姿闭环")
    print("=" * 64)
    print(f"[地图] {args_cli.map} shape={grid.shape} origin={origin} resolution={resolution}")
    print(f"[起终点] start={start} goal={goal}")

    if is_occupied(grid, origin, resolution, *start) or is_occupied(grid, origin, resolution, *goal):
        raise RuntimeError("起点或终点位于障碍物内")

    planner = AStarPlanner(
        grid_resolution=resolution,
        heuristic_weight=float(global_config["heuristic_weight"]),
        min_distance_to_goal=float(global_config["min_distance_to_goal"]),
        origin=origin,
    )
    global_path = planner.plan(grid, start, goal, safety_dilation=safety_dilation)
    if not global_path:
        raise RuntimeError(f"A* 未找到路径（safety_dilation={safety_dilation}）")
    print(
        f"[A*] 路径点={len(global_path)}, 长度={path_length(global_path):.2f}m, "
        f"膨胀={safety_dilation}格"
    )

    local_params = DWAParams(
        predict_time=float(local_config["predict_time"]),
        dt=float(local_config["dt"]),
        max_linear_vel=float(local_config["max_linear_vel"]),
        max_angular_vel=float(local_config["max_angular_vel"]),
        goal_tolerance_pos=float(local_config["goal_tolerance"]["pos"]),
        goal_tolerance_yaw=float(local_config["goal_tolerance"]["yaw"]),
        obstacle_safety=float(local_config["obstacle_safety_distance"]),
        grid_resolution=resolution,
        lookahead=float(local_config["lookahead"]),
        alpha_heading=float(local_config["alpha_heading"]),
        alpha_clearance=float(local_config["alpha_clearance"]),
        alpha_velocity=float(local_config["alpha_velocity"]),
    )
    dwa = DWAPlanner(local_params)
    dwa.set_occupancy_grid(grid, origin=origin)
    print(
        f"[DWA] 前瞻={local_params.lookahead}m, 安全距离={local_params.obstacle_safety}m, "
        f"最大速度={local_params.max_linear_vel}m/s"
    )

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    )
    sim.set_camera_view(eye=[12.0, -6.0, 8.0], target=[5.0, 4.0, 0.5])
    scene = InteractiveScene(HospitalNavigationSceneCfg(num_envs=1, env_spacing=5.0))
    sim.reset()

    robot = scene["robot"]
    scene.update(sim.get_physics_dt())
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    write_pose(robot, start[0], start[1], 0.4, 0.0, 0.0, 0.0)
    scene.write_data_to_sim()

    print(f"[场景] 等待 Go2 站稳（{args_cli.settle_steps} 个物理步）...")
    for _ in range(args_cli.settle_steps):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    _, _, base_z, _ = measure_pose(robot)
    print(f"[场景] Go2 root 高度={base_z:.3f}m，开始导航")

    yaw = initial_heading(global_path, start)
    planned_pose = (start[0], start[1], yaw)
    write_pose(robot, *planned_pose[:2], base_z, yaw, 0.0, 0.0)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    scene.write_data_to_sim()
    scene.update(sim.get_physics_dt())

    physics_dt = sim.get_physics_dt()
    substeps = max(1, int(round(local_params.dt / physics_dt)))
    planned_path = [(planned_pose[0], planned_pose[1])]
    actual_path = []
    tracking_errors = []
    collision_steps = 0
    zero_streak = 0
    success = False
    failure_reason = None

    for step in range(args_cli.max_steps):
        x, y, current_yaw = planned_pose
        goal_distance = math.hypot(goal[0] - x, goal[1] - y)
        if goal_distance <= local_params.goal_tolerance_pos:
            success = True
            break

        linear_vel, angular_vel = dwa.step(global_path, planned_pose)
        if abs(linear_vel) < 1e-9 and abs(angular_vel) < 1e-9:
            zero_streak += 1
            if zero_streak >= args_cli.max_zero_steps:
                failure_reason = "DWA 连续输出零速度"
                break
        else:
            zero_streak = 0

        next_yaw = wrap_angle(current_yaw + angular_vel * local_params.dt)
        next_x = x + linear_vel * math.cos(next_yaw) * local_params.dt
        next_y = y + linear_vel * math.sin(next_yaw) * local_params.dt
        if is_occupied(grid, origin, resolution, next_x, next_y):
            collision_steps += 1
            failure_reason = f"DWA 轨迹进入障碍物 ({next_x:.2f}, {next_y:.2f})"
            break

        move_pose(
            robot,
            scene,
            sim,
            planned_pose,
            (next_x, next_y, next_yaw),
            base_z,
            linear_vel,
            angular_vel,
            substeps,
        )
        planned_pose = (next_x, next_y, next_yaw)
        actual_x, actual_y, _, _ = measure_pose(robot)
        planned_path.append((next_x, next_y))
        actual_path.append((actual_x, actual_y))
        tracking_errors.append(math.hypot(actual_x - next_x, actual_y - next_y))

        if step % 20 == 0:
            print(
                f"[控制] step={step:03d} pose=({next_x:6.2f},{next_y:6.2f}) "
                f"v={linear_vel:4.2f} w={angular_vel:5.2f} 距目标={goal_distance:5.2f}m"
            )

    write_pose(robot, planned_pose[0], planned_pose[1], base_z, planned_pose[2], 0.0, 0.0)
    scene.write_data_to_sim()
    for _ in range(5):
        sim.step()
        scene.update(physics_dt)

    final_x, final_y, _, final_yaw = measure_pose(robot)
    final_distance = math.hypot(goal[0] - final_x, goal[1] - final_y)
    success = success and final_distance <= local_params.goal_tolerance_pos + 1e-3
    if not success and failure_reason is None:
        failure_reason = f"超过最大控制步数，距目标 {final_distance:.2f}m"

    metrics = {
        "success": bool(success),
        "failure_reason": failure_reason,
        "start": list(start),
        "goal": list(goal),
        "safety_dilation_cells": safety_dilation,
        "dwa": {
            "lookahead_m": local_params.lookahead,
            "obstacle_safety_m": local_params.obstacle_safety,
            "max_linear_vel_mps": local_params.max_linear_vel,
            "max_angular_vel_radps": local_params.max_angular_vel,
            "control_dt_s": local_params.dt,
        },
        "global_path_points": len(global_path),
        "global_path_length_m": path_length(global_path),
        "control_steps": len(planned_path) - 1,
        "simulated_duration_s": (len(planned_path) - 1) * local_params.dt,
        "final_pose_xy_yaw": [final_x, final_y, final_yaw],
        "final_distance_to_goal_m": final_distance,
        "raw_grid_collision_steps": collision_steps,
        "max_tracking_error_m": max(tracking_errors) if tracking_errors else 0.0,
        "mean_tracking_error_m": float(np.mean(tracking_errors)) if tracking_errors else 0.0,
        "base_height_m": base_z,
    }

    metrics_path = args_cli.output_dir / "hospital_closed_loop_metrics.json"
    trajectory_path = args_cli.output_dir / "hospital_closed_loop_trajectory.npz"
    image_path = args_cli.output_dir / "hospital_closed_loop.png"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    np.savez(
        trajectory_path,
        global_path=np.asarray(global_path),
        planned_path=np.asarray(planned_path),
        actual_path=np.asarray(actual_path),
    )
    try:
        save_visualization(
            grid,
            meta,
            global_path,
            planned_path,
            actual_path,
            start,
            goal,
            success,
            image_path,
        )
    except Exception as error:
        print(f"[可视化跳过] {error}")

    print("-" * 64)
    print(
        f"[结果] success={success}, 控制步={len(planned_path) - 1}, "
        f"终点误差={final_distance:.3f}m, 最大跟踪误差={metrics['max_tracking_error_m']:.4f}m"
    )
    print(f"[输出] {metrics_path}")
    print(f"[输出] {trajectory_path}")
    if image_path.exists():
        print(f"[输出] {image_path}")
    if not success:
        print(f"[失败] {failure_reason}")

    # Isaac Sim 5.1 在部分场景关闭 PhysX 时可能长时间阻塞。主线程限时等待，
    # 清理完成则正常退出，超时则直接结束进程。
    import threading

    sys.stdout.flush()
    sys.stderr.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(0)


if __name__ == "__main__":
    main()
