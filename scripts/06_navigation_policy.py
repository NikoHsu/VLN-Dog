#!/usr/bin/env python3
"""阶段 6: 医院地图 A* + DWA + Go2 预训练 locomotion policy 闭环。

运行:
    cd /home/k/IsaacLab && CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/06_navigation_policy.py --headless

DWA 以 10 Hz 产生 (v, w)，策略以 50 Hz 输出 12 个关节位置目标。
"""

import argparse
import json
import math
import os
import sys
import threading
from pathlib import Path

from isaaclab.app import AppLauncher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

HOSPITAL_USD = str(PROJECT_ROOT / "assets/hospital_local.usda")
DEFAULT_POLICY = PROJECT_ROOT / "checkpoints/go2_flat/physx_policy.pt"
DEFAULT_MAP = PROJECT_ROOT / "output/stage5/hospital_grid.npy"
DEFAULT_META = PROJECT_ROOT / "output/stage5/hospital_grid_meta.json"
CONFIG_PATH = PROJECT_ROOT / "config/navigation.yaml"
OUTPUT_DIR = PROJECT_ROOT / "output/stage6"


def parse_args():
    parser = argparse.ArgumentParser(description="Go2 策略 + 医院导航闭环")
    parser.add_argument("--start", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--goal", nargs=2, type=float, default=(9.8, 7.7), metavar=("X", "Y"))
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-control-steps", type=int, default=600)
    parser.add_argument("--max-zero-steps", type=int, default=20)
    parser.add_argument("--goal-tolerance", type=float, default=0.35)
    parser.add_argument("--settle-steps", type=int, default=100)
    parser.add_argument("--policy-warmup-steps", type=int, default=25)
    parser.add_argument("--stop-policy-steps", type=int, default=50)
    parser.add_argument("--safety-dilation", type=int, default=None)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402

from vlm_dog.control import LocomotionController  # noqa: E402
from vlm_dog.navigation.global_planner import AStarPlanner  # noqa: E402
from vlm_dog.navigation.local_planner import DWAParams, DWAPlanner  # noqa: E402


@configclass
class PolicyNavigationSceneCfg(InteractiveSceneCfg):
    hospital = AssetBaseCfg(
        prim_path="/World/Hospital",
        spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_quaternion(yaw):
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def quaternion_to_yaw(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def get_pose(robot):
    pose = robot.data.root_pose_w[0]
    position = pose[:3].detach().cpu().numpy()
    yaw = quaternion_to_yaw(pose[3:7].detach().cpu().numpy())
    upright = float(-robot.data.projected_gravity_b[0, 2].detach().cpu())
    return float(position[0]), float(position[1]), float(position[2]), float(yaw), upright


def path_length(path):
    return sum(
        math.hypot(path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1])
        for index in range(1, len(path))
    )


def initial_heading(path, start, distance=0.5):
    for point in path:
        if math.hypot(point[0] - start[0], point[1] - start[1]) >= distance:
            return math.atan2(point[1] - start[1], point[0] - start[0])
    return math.atan2(path[-1][1] - start[1], path[-1][0] - start[0])


def world_to_cell(grid, origin, resolution, x, y):
    row = int(math.floor((y - origin[1]) / resolution))
    col = int(math.floor((x - origin[0]) / resolution))
    if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
        return None
    return row, col


def is_occupied(grid, origin, resolution, x, y):
    cell = world_to_cell(grid, origin, resolution, x, y)
    return cell is None or bool(grid[cell])


def policy_step(controller, robot, scene, sim, substeps):
    controller.act()
    for _ in range(substeps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())


def set_root_pose(robot, x, y, z, yaw):
    qw, qx, qy, qz = yaw_to_quaternion(yaw)
    pose = torch.tensor([[x, y, z, qw, qx, qy, qz]], dtype=torch.float32, device=robot.device)
    velocity = torch.zeros((1, 6), dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(velocity)


def save_visualization(grid, meta, global_path, actual_path, start, goal, success, output_path):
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
    actual = np.asarray(actual_path)
    axis.plot(global_x, global_y, color="tab:blue", linewidth=1.5, alpha=0.7, label="A* path")
    axis.plot(actual[:, 0], actual[:, 1], color="tab:orange", linewidth=2.0, label="Go2 policy")
    axis.plot(*start, "go", markersize=8, label="Start")
    axis.plot(*goal, "r*", markersize=12, label="Goal")
    axis.set_title(f"Policy navigation ({'success' if success else 'failed'})")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main():
    if not args_cli.policy.exists():
        raise FileNotFoundError(f"策略不存在: {args_cli.policy}")
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, encoding="utf-8") as file:
        config = yaml.safe_load(file)["navigation"]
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

    print("=" * 64)
    print("阶段 6: A* + DWA + Go2 locomotion policy")
    print("=" * 64)
    print(f"[策略] {args_cli.policy}")
    print(f"[路线] start={start} goal={goal}")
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
        raise RuntimeError("A* 未找到路径")
    print(f"[A*] 路径点={len(global_path)}, 长度={path_length(global_path):.2f}m")

    local_params = DWAParams(
        predict_time=float(local_config["predict_time"]),
        dt=float(local_config["dt"]),
        max_linear_vel=float(local_config["max_linear_vel"]),
        max_angular_vel=float(local_config["max_angular_vel"]),
        goal_tolerance_pos=float(local_config["goal_tolerance"]["pos"]),
        obstacle_safety=float(local_config["obstacle_safety_distance"]),
        grid_resolution=resolution,
        lookahead=float(local_config["lookahead"]),
        alpha_heading=float(local_config["alpha_heading"]),
        alpha_clearance=float(local_config["alpha_clearance"]),
        alpha_velocity=float(local_config["alpha_velocity"]),
    )
    dwa = DWAPlanner(local_params)
    dwa.set_occupancy_grid(grid, origin=origin)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    sim.set_camera_view(eye=[12.0, -6.0, 8.0], target=[5.0, 4.0, 0.5])
    scene = InteractiveScene(PolicyNavigationSceneCfg(num_envs=1, env_spacing=5.0))
    sim.reset()
    robot = scene["robot"]
    scene.update(sim.get_physics_dt())

    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    set_root_pose(robot, start[0], start[1], 0.4, 0.0)
    scene.write_data_to_sim()
    for _ in range(args_cli.settle_steps):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    controller = LocomotionController(args_cli.policy, device=str(robot.device))
    controller.attach(robot)
    controller.stop()
    for _ in range(args_cli.policy_warmup_steps):
        policy_step(controller, robot, scene, sim, 4)

    initial_yaw = initial_heading(global_path, start)
    _, _, warm_height, _, _ = get_pose(robot)
    set_root_pose(robot, start[0], start[1], warm_height, initial_yaw)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    controller.reset()
    scene.write_data_to_sim()
    scene.update(sim.get_physics_dt())

    physics_dt = sim.get_physics_dt()
    policy_dt = 0.02
    policy_substeps = int(round(policy_dt / physics_dt))
    policy_steps_per_control = int(round(local_params.dt / policy_dt))
    print(
        f"[频率] DWA={1.0 / local_params.dt:.0f}Hz, policy={1.0 / policy_dt:.0f}Hz, "
        f"每控制步 {policy_steps_per_control} 次策略推理"
    )

    actual_path = []
    command_history = []
    heights = []
    upright_values = []
    velocity_errors = []
    collision_steps = 0
    zero_streak = 0
    success = False
    failure_reason = None

    for control_step in range(args_cli.max_control_steps):
        x, y, z, yaw, upright = get_pose(robot)
        actual_path.append((x, y))
        heights.append(z)
        upright_values.append(upright)
        goal_distance = math.hypot(goal[0] - x, goal[1] - y)
        if goal_distance <= args_cli.goal_tolerance:
            success = True
            break
        if upright < 0.35 or z < 0.10:
            failure_reason = f"机器人失稳: height={z:.2f}, upright={upright:.2f}"
            break
        if is_occupied(grid, origin, resolution, x, y):
            collision_steps += 1
            failure_reason = f"机器人进入障碍物 ({x:.2f}, {y:.2f})"
            break

        linear_vel, angular_vel = dwa.step(global_path, (x, y, yaw))
        if abs(linear_vel) < 1e-9 and abs(angular_vel) < 1e-9:
            zero_streak += 1
            if zero_streak >= args_cli.max_zero_steps:
                failure_reason = "DWA 连续输出零速度"
                break
        else:
            zero_streak = 0

        controller.send_command(linear_vel, angular_vel)
        command_history.append((linear_vel, angular_vel))
        for _ in range(policy_steps_per_control):
            policy_step(controller, robot, scene, sim, policy_substeps)
            observed_vx = float(robot.data.root_lin_vel_b[0, 0].detach().cpu())
            velocity_errors.append(abs(observed_vx - linear_vel))

        if control_step % 10 == 0:
            print(
                f"[导航] step={control_step:03d} pose=({x:5.2f},{y:5.2f}) "
                f"cmd=({linear_vel:4.2f},{angular_vel:5.2f}) 距目标={goal_distance:5.2f}m"
            )

    controller.stop()
    for _ in range(args_cli.stop_policy_steps):
        policy_step(controller, robot, scene, sim, policy_substeps)

    final_x, final_y, final_z, final_yaw, final_upright = get_pose(robot)
    actual_path.append((final_x, final_y))
    final_distance = math.hypot(goal[0] - final_x, goal[1] - final_y)
    success = success and final_distance <= args_cli.goal_tolerance + 0.05
    if not success and failure_reason is None:
        failure_reason = f"超过最大控制步数，距目标 {final_distance:.2f}m"

    metrics = {
        "success": bool(success),
        "failure_reason": failure_reason,
        "policy": str(args_cli.policy),
        "start": list(start),
        "goal": list(goal),
        "goal_tolerance_m": args_cli.goal_tolerance,
        "global_path_points": len(global_path),
        "global_path_length_m": path_length(global_path),
        "control_steps": len(command_history),
        "simulated_duration_s": len(command_history) * local_params.dt,
        "final_pose_xy_yaw": [final_x, final_y, final_yaw],
        "final_distance_to_goal_m": final_distance,
        "final_height_m": final_z,
        "final_upright": final_upright,
        "min_height_m": min(heights) if heights else final_z,
        "min_upright": min(upright_values) if upright_values else final_upright,
        "raw_grid_collision_steps": collision_steps,
        "mean_abs_velocity_tracking_error_mps": float(np.mean(velocity_errors)) if velocity_errors else 0.0,
        "max_abs_velocity_tracking_error_mps": max(velocity_errors) if velocity_errors else 0.0,
    }

    metrics_path = args_cli.output_dir / "navigation_policy_metrics.json"
    trajectory_path = args_cli.output_dir / "navigation_policy_trajectory.npz"
    image_path = args_cli.output_dir / "navigation_policy.png"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    np.savez(
        trajectory_path,
        global_path=np.asarray(global_path),
        actual_path=np.asarray(actual_path),
        commands=np.asarray(command_history),
    )
    try:
        save_visualization(
            grid, meta, global_path, actual_path, start, goal, success, image_path
        )
    except Exception as error:
        print(f"[可视化跳过] {error}")

    print("-" * 64)
    print(
        f"[结果] success={success}, 控制步={len(command_history)}, 终点误差={final_distance:.3f}m, "
        f"最低直立度={metrics['min_upright']:.2f}"
    )
    print(f"[输出] {metrics_path}")
    if not success:
        print(f"[失败] {failure_reason}")

    sys.stdout.flush()
    sys.stderr.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(0)


if __name__ == "__main__":
    main()
