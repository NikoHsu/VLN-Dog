#!/usr/bin/env python3
"""封面包场：医院场景 + 静止 Unitree 人形机器人 + 可键盘控制的 Spot。

运行:
    cd /home/k/IsaacLab
    CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/15_cover_scene.py \
        --enable_cameras --output-dir /home/k/vlm-dog/output/cover_scene

键盘:
    ↑/↓ 前后，←/→ 横移，Z/X 转向，P 截图，ESC 退出。
"""

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

from isaaclab.app import AppLauncher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

HOSPITAL_USD = str(PROJECT_ROOT / "assets/hospital_local.usda")
SPOT_POLICY = PROJECT_ROOT / "checkpoints/spot/spot_policy.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="医院双机器人封面场景")
    parser.add_argument("--spot-policy", type=Path, default=SPOT_POLICY)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output/cover_scene",
    )
    parser.add_argument("--spot-start", nargs=2, type=float, default=(0.0, -0.8))
    parser.add_argument("--companion-start", nargs=2, type=float, default=(0.0, 0.8))
    parser.add_argument("--companion", choices=("g1", "h1", "go2"), default="g1")
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument("--spot-usd", type=Path, default=None)
    parser.add_argument("--companion-usd", type=Path, default=None)
    parser.add_argument("--camera-mode", choices=("wide", "follow"), default="wide")
    parser.add_argument("--camera-distance", type=float, default=4.5)
    parser.add_argument("--camera-height", type=float, default=1.45)
    parser.add_argument("--camera-lookahead", type=float, default=1.2)
    parser.add_argument("--camera-look-height", type=float, default=0.38)
    parser.add_argument("--keyboard-forward-speed", type=float, default=0.8)
    parser.add_argument("--keyboard-lateral-speed", type=float, default=0.35)
    parser.add_argument("--keyboard-yaw-speed", type=float, default=0.8)
    parser.add_argument("--no-auto-snapshot", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import torch  # noqa: E402
import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.spot import SPOT_CFG  # noqa: E402
from isaaclab_assets.robots.unitree import (  # noqa: E402
    G1_CFG,
    H1_CFG,
    UNITREE_GO2_CFG,
)

from vlm_dog.control import LocomotionController  # noqa: E402


def yaw_to_quaternion(yaw):
    return (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))


def set_root_pose(robot, x, y, z, yaw):
    pose = torch.tensor(
        [[x, y, z, *yaw_to_quaternion(yaw)]],
        dtype=torch.float32,
        device=robot.device,
    )
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(
        torch.zeros((1, 6), dtype=torch.float32, device=robot.device)
    )


def get_pose(robot):
    pose = robot.data.root_pose_w[0].detach().cpu().numpy()
    w, _, _, z = pose[3:7]
    yaw = math.atan2(2.0 * (w * z), 1.0 - 2.0 * (z * z))
    return float(pose[0]), float(pose[1]), float(pose[2]), float(yaw)


def build_robots():
    yaw = math.radians(args_cli.yaw_deg)
    spot_usd = (
        str(args_cli.spot_usd.expanduser().resolve())
        if args_cli.spot_usd is not None
        else SPOT_CFG.spawn.usd_path
    )
    companion_cfg = {
        "g1": G1_CFG,
        "h1": H1_CFG,
        "go2": UNITREE_GO2_CFG,
    }[args_cli.companion]
    companion_height = {
        "g1": 0.74,
        "h1": 1.05,
        "go2": 0.4,
    }[args_cli.companion]
    companion_usd = (
        str(args_cli.companion_usd.expanduser().resolve())
        if args_cli.companion_usd is not None
        else companion_cfg.spawn.usd_path
    )
    companion_spawn = companion_cfg.spawn.replace(
        usd_path=companion_usd,
        articulation_props=companion_cfg.spawn.articulation_props.replace(
            fix_root_link=True
        ),
    )
    companion_display_cfg = companion_cfg.replace(
        prim_path="{ENV_REGEX_NS}/CompanionRobot",
        spawn=companion_spawn,
        init_state=companion_cfg.init_state.replace(
            pos=(
                args_cli.companion_start[0],
                args_cli.companion_start[1],
                companion_height,
            ),
            rot=yaw_to_quaternion(yaw),
        ),
    )
    spot_cfg = SPOT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Spot",
        spawn=SPOT_CFG.spawn.replace(usd_path=spot_usd),
        init_state=SPOT_CFG.init_state.replace(
            pos=(args_cli.spot_start[0], args_cli.spot_start[1], 0.5),
            rot=yaw_to_quaternion(yaw),
        ),
    )
    return companion_display_cfg, spot_cfg


def build_scene_cfg():
    companion_cfg, spot_cfg = build_robots()

    @configclass
    class CoverSceneCfg(InteractiveSceneCfg):
        hospital: AssetBaseCfg = AssetBaseCfg(
            prim_path="/World/Hospital",
            spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
        )
        companion: ArticulationCfg = companion_cfg
        spot: ArticulationCfg = spot_cfg

    return CoverSceneCfg


def update_camera(sim, spot, companion):
    sx, sy, sz, yaw = get_pose(spot)
    gx, gy, _, _ = get_pose(companion)
    if args_cli.camera_mode == "wide":
        center_x = 0.5 * (sx + gx)
        center_y = 0.5 * (sy + gy)
        center_z = max(sz, 0.5)
    else:
        center_x, center_y, center_z = sx, sy, sz

    forward = (math.cos(yaw), math.sin(yaw))
    eye = (
        center_x - args_cli.camera_distance * forward[0],
        center_y - args_cli.camera_distance * forward[1],
        center_z + args_cli.camera_height,
    )
    target = (
        center_x + args_cli.camera_lookahead * forward[0],
        center_y + args_cli.camera_lookahead * forward[1],
        args_cli.camera_look_height,
    )
    sim.set_camera_view(eye=eye, target=target)


def save_viewport_snapshot(output_path):
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        viewport = get_active_viewport()
        if viewport is None:
            print("[截图] 当前没有活动视口")
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            output_path.unlink()
        capture_viewport_to_file(viewport, file_path=str(output_path), is_hdr=False)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            sim_app.update()
            if output_path.exists() and output_path.stat().st_size > 0:
                print(f"[截图] {output_path}")
                return
            time.sleep(1.0 / 60.0)
        print("[截图] 超时，未生成文件")
    except Exception as error:
        print(f"[截图] 失败: {error}")


def policy_step(controller, spot, companion, scene, sim, substeps, companion_target):
    controller.act()
    for _ in range(substeps):
        companion.set_joint_position_target(companion_target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())


def main():
    if not args_cli.spot_policy.exists():
        raise FileNotFoundError(f"Spot 策略不存在: {args_cli.spot_policy}")
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print(
        "封面包场：医院 + Unitree "
        f"{args_cli.companion.upper()} + Boston Dynamics Spot"
    )
    print("=" * 64)

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=0.002,
            device=args_cli.device,
            render=sim_utils.RenderCfg(
                enable_ambient_occlusion=True,
                enable_reflections=True,
                enable_global_illumination=False,
            ),
        )
    )
    scene = InteractiveScene(build_scene_cfg()(num_envs=1, env_spacing=5.0))
    sim.reset()

    companion = scene["companion"]
    spot = scene["spot"]
    scene.update(sim.get_physics_dt())

    companion_target = companion.data.default_joint_pos.clone()
    spot_target = spot.data.default_joint_pos.clone()
    companion.write_joint_state_to_sim(
        companion_target,
        companion.data.default_joint_vel,
    )
    spot.write_joint_state_to_sim(spot_target, spot.data.default_joint_vel)
    companion.set_joint_position_target(companion_target)
    spot.set_joint_position_target(spot_target)
    set_root_pose(
        spot,
        args_cli.spot_start[0],
        args_cli.spot_start[1],
        0.5,
        math.radians(args_cli.yaw_deg),
    )

    for _ in range(120):
        companion.set_joint_position_target(companion_target)
        spot.set_joint_position_target(spot_target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())

    controller = LocomotionController(
        args_cli.spot_policy,
        action_scale=0.2,
        policy_dt=0.02,
        device=str(spot.device),
    )
    controller.attach(spot)
    controller.stop()
    for _ in range(40):
        policy_step(
            controller,
            spot,
            companion,
            scene,
            sim,
            10,
            companion_target,
        )

    update_camera(sim, spot, companion)
    for _ in range(10):
        sim.render()

    if not args_cli.no_auto_snapshot and not args_cli.headless:
        save_viewport_snapshot(args_cli.output_dir / "cover_scene.png")

    keyboard_state = {"exit": False, "snapshot": False}
    keyboard = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.keyboard_forward_speed,
            v_y_sensitivity=args_cli.keyboard_lateral_speed,
            omega_z_sensitivity=args_cli.keyboard_yaw_speed,
            sim_device=str(spot.device),
        )
    )
    keyboard.add_callback("ESCAPE", lambda: keyboard_state.__setitem__("exit", True))
    keyboard.add_callback("P", lambda: keyboard_state.__setitem__("snapshot", True))
    keyboard._INPUT_KEY_MAPPING.update(
        {
            "W": np.asarray([1.0, 0.0, 0.0]) * args_cli.keyboard_forward_speed,
            "S": np.asarray([-1.0, 0.0, 0.0]) * args_cli.keyboard_forward_speed,
            "A": np.asarray([0.0, 1.0, 0.0]) * args_cli.keyboard_lateral_speed,
            "D": np.asarray([0.0, -1.0, 0.0]) * args_cli.keyboard_lateral_speed,
        }
    )
    keyboard.reset()
    try:
        import omni.appwindow

        omni.appwindow.get_default_app_window().focus()
    except Exception as error:
        print(f"[键盘] 自动聚焦失败，请手动点击视口: {error}")

    print("[键盘] ↑/↓ 或 W/S 前后 | ←/→ 或 A/D 横移 | Z/X 转向 | P 截图 | ESC 退出")
    print("[键盘] 请先点击 Isaac Sim 视口，让窗口获得键盘焦点")
    print(f"[截图] 自动封面 -> {args_cli.output_dir / 'cover_scene.png'}")

    step = 0
    while sim_app.is_running() and not keyboard_state["exit"]:
        command = keyboard.advance().detach().cpu().tolist()
        linear_vel, lateral_vel, angular_vel = (
            float(command[0]),
            float(command[1]),
            float(command[2]),
        )
        controller.send_command(
            linear_vel,
            angular_vel,
            lateral_vel=lateral_vel,
        )
        policy_step(
            controller,
            spot,
            companion,
            scene,
            sim,
            10,
            companion_target,
        )
        update_camera(sim, spot, companion)
        sim.render()

        if keyboard_state["snapshot"]:
            keyboard_state["snapshot"] = False
            backup_index = len(list(args_cli.output_dir.glob("cover_scene_*.png")))
            save_viewport_snapshot(
                args_cli.output_dir / f"cover_scene_{backup_index + 1:02d}.png"
            )

        if step % 50 == 0:
            x, y, z, yaw = get_pose(spot)
            print(
                f"[键盘] step={step:04d} spot=({x:5.2f},{y:5.2f},{z:4.2f}) "
                f"yaw={math.degrees(yaw):6.1f}° "
                f"cmd=({linear_vel:4.2f},{lateral_vel:4.2f},{angular_vel:4.2f})"
            )
        step += 1
        time.sleep(0.01)

    controller.stop()
    for _ in range(30):
        policy_step(
            controller,
            spot,
            companion,
            scene,
            sim,
            10,
            companion_target,
        )

    print("[退出] 关闭场景")
    sys.stdout.flush()
    sys.stderr.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(0)


if __name__ == "__main__":
    main()
