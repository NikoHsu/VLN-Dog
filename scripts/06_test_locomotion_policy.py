#!/usr/bin/env python3
"""阶段 6 烟测：加载官方 Go2 策略并执行直行/停止。

运行:
    cd /home/k/IsaacLab && CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/06_test_locomotion_policy.py --headless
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
OUTPUT_DIR = PROJECT_ROOT / "output/stage6"


def parse_args():
    parser = argparse.ArgumentParser(description="Go2 locomotion policy 烟测")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--forward-speed", type=float, default=0.5)
    parser.add_argument("--forward-steps", type=int, default=150)
    parser.add_argument("--settle-policy-steps", type=int, default=50)
    parser.add_argument("--stop-policy-steps", type=int, default=50)
    parser.add_argument("--action-scale", type=float, default=0.25)
    parser.add_argument(
        "--policy-joint-order",
        choices=("source", "physx"),
        default="physx",
        help="source=Newton 按腿分组顺序；physx=Isaac Lab 按关节类型分组顺序",
    )
    parser.add_argument("--max-linear-accel", type=float, default=1.2)
    parser.add_argument("--max-angular-accel", type=float, default=3.0)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import torch  # noqa: E402
import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402

from vlm_dog.control import GO2_POLICY_JOINT_NAMES, LocomotionController  # noqa: E402


@configclass
class PolicyTestSceneCfg(InteractiveSceneCfg):
    hospital = AssetBaseCfg(
        prim_path="/World/Hospital",
        spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def quaternion_to_rpy(quaternion):
    w, x, y, z = quaternion
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def get_pose(robot):
    pose = robot.data.root_pose_w[0].detach().cpu().numpy()
    roll, pitch, yaw = quaternion_to_rpy(pose[3:7])
    return float(pose[0]), float(pose[1]), float(pose[2]), roll, pitch, yaw


def apply_policy_step(controller, robot, scene, sim, substeps):
    controller.act()
    for _ in range(substeps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())


def main():
    if not args_cli.policy.exists():
        raise FileNotFoundError(f"策略不存在: {args_cli.policy}")
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("阶段 6 烟测: Go2 预训练 locomotion policy")
    print("=" * 64)
    print(f"[策略] {args_cli.policy}")

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    sim.set_camera_view(eye=[5.0, -3.0, 3.0], target=[1.0, 0.0, 0.4])
    scene = InteractiveScene(PolicyTestSceneCfg(num_envs=1, env_spacing=5.0))
    sim.reset()
    robot = scene["robot"]
    scene.update(sim.get_physics_dt())
    print(f"[关节顺序] {robot.data.joint_names}")
    print(f"[默认关节位置] {robot.data.default_joint_pos[0].detach().cpu().tolist()}")

    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.write_root_pose_to_sim(
        torch.tensor([[0.0, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=robot.device)
    )
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
    scene.write_data_to_sim()
    for _ in range(100):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    controller = LocomotionController(
        args_cli.policy,
        action_scale=args_cli.action_scale,
        max_linear_accel=args_cli.max_linear_accel,
        max_angular_accel=args_cli.max_angular_accel,
        device=str(robot.device),
        policy_joint_names=(
            GO2_POLICY_JOINT_NAMES if args_cli.policy_joint_order == "source" else None
        ),
    )
    controller.attach(robot)
    policy_steps = 4
    start_pose = get_pose(robot)
    trajectory = [start_pose[:3]]
    command_history = []
    heights = []
    upright_values = []

    def log_state(label, step):
        x, y, z, roll, pitch, yaw = get_pose(robot)
        gravity = robot.data.projected_gravity_b[0].detach().cpu().numpy()
        upright = float(-gravity[2])
        heights.append(z)
        upright_values.append(upright)
        trajectory.append((x, y, z))
        print(
            f"[{label}] step={step:03d} pos=({x:5.2f},{y:5.2f},{z:4.2f}) "
            f"rpy=({roll:5.2f},{pitch:5.2f},{yaw:5.2f}) upright={upright:4.2f}"
        )

    print("[控制] 零速度稳定")
    controller.stop()
    for step in range(args_cli.settle_policy_steps):
        apply_policy_step(controller, robot, scene, sim, policy_steps)
        if step % 10 == 0:
            log_state("静站", step)

    print(f"[控制] 前进 {args_cli.forward_speed:.2f} m/s")
    controller.send_command(args_cli.forward_speed, 0.0)
    command_history.append(controller.command)
    for step in range(args_cli.forward_steps):
        apply_policy_step(controller, robot, scene, sim, policy_steps)
        if step % 15 == 0:
            log_state("前进", step)

    print("[控制] 停止")
    controller.stop()
    command_history.append(controller.command)
    for step in range(args_cli.stop_policy_steps):
        apply_policy_step(controller, robot, scene, sim, policy_steps)
        if step % 10 == 0:
            log_state("停止", step)

    final_pose = get_pose(robot)
    distance = math.hypot(final_pose[0] - start_pose[0], final_pose[1] - start_pose[1])
    success = distance >= 0.5 and min(upright_values) >= 0.5 and min(heights) >= 0.15
    metrics = {
        "success": bool(success),
        "policy": str(args_cli.policy),
        "joint_names": list(robot.data.joint_names),
        "start_pose": list(start_pose),
        "final_pose": list(final_pose),
        "travel_distance_m": distance,
        "min_height_m": min(heights),
        "min_upright": min(upright_values),
        "forward_command_mps": args_cli.forward_speed,
        "action_scale": args_cli.action_scale,
        "policy_joint_order": args_cli.policy_joint_order,
        "max_linear_accel_mps2": args_cli.max_linear_accel,
        "policy_dt_s": 0.02,
        "physics_dt_s": sim.get_physics_dt(),
    }
    metrics_path = args_cli.output_dir / "locomotion_policy_test.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    np.save(args_cli.output_dir / "locomotion_policy_test_trajectory.npy", np.asarray(trajectory))
    print("-" * 64)
    print(
        f"[结果] success={success}, 位移={distance:.2f}m, "
        f"最低高度={min(heights):.2f}m, 最小直立度={min(upright_values):.2f}"
    )
    print(f"[输出] {metrics_path}")

    sys.stdout.flush()
    sys.stderr.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(0)


if __name__ == "__main__":
    main()
