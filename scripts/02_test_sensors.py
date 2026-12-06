#!/usr/bin/env python3
"""阶段 2: 传感器测试

在 Isaac Sim 仿真中创建 Unitree Go2 + RGB-D 相机场景，
验证相机数据获取流程。

运行方式:
    cd /home/k/IsaacLab && conda deactivate
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/02_test_sensors.py --enable_cameras

注意: 需要未激活 conda 环境（见 README 坑 2）。
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VLM-Dog 传感器测试")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
MAX_STEPS = 2000


# 检查相机渲染开关
if not args_cli.enable_cameras:
    print("\n[错误] 缺少 --enable_cameras 参数。")
    print("正确运行方式:")
    print("  cd /home/k/IsaacLab && conda deactivate")
    print("  ./isaaclab.sh -p /home/k/vlm-dog/scripts/02_test_sensors.py --enable_cameras\n")
    simulation_app.close()
    import sys
    sys.exit(1)

import torch
import cv2
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG


@configclass
class Go2CameraSceneCfg(InteractiveSceneCfg):
    """Go2 + RGB-D 相机测试场景。"""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )

    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
        update_period=0.1,
        height=480,
        width=640,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.35, 0.0, 0.05),
            rot=(0.5, -0.5, 0.5, -0.5),
            convention="ros",
        ),
    )


def main():
    print("=" * 56)
    print("阶段 2: Go2 + RGB-D 相机测试")
    print("=" * 56)

    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[3.5, 3.5, 3.5], target=[0.0, 0.0, 0.35])

    scene_cfg = Go2CameraSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    print("[阶段2] 仿真就绪。每 100 步输出一次相机数据。")
    print("[阶段2] 按 Ctrl+C 退出。\n")

    while simulation_app.is_running() and count < MAX_STEPS:
        if count % 500 == 0:
            root_state = scene["robot"].data.default_root_state.clone()
            root_state[:, :3] += scene.env_origins
            scene["robot"].write_root_pose_to_sim(root_state[:, :7])
            scene["robot"].write_root_velocity_to_sim(root_state[:, 7:])
            joint_pos = scene["robot"].data.default_joint_pos.clone()
            joint_vel = scene["robot"].data.default_joint_vel.clone()
            scene["robot"].write_joint_state_to_sim(joint_pos, joint_vel)
            scene.reset()
            print("[阶段2] 机器人已重置。")

        scene["robot"].set_joint_position_target(
            scene["robot"].data.default_joint_pos
        )

        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)

        if count % 100 == 1:
            rgb = scene["camera"].data.output["rgb"]
            depth = scene["camera"].data.output["distance_to_image_plane"]
            rgb_np = rgb[0].cpu().numpy().astype(np.uint8)
            from PIL import Image as PILImage
            import os
            out_dir = "/home/k/vlm-dog/output/stage2"
            os.makedirs(out_dir, exist_ok=True)
            PILImage.fromarray(rgb_np).save(f"{out_dir}/rgb_{count:05d}.png")
            print(
                f"[步骤 {count:5d}]  RGB  shape: {rgb.shape}  |  "
                f"Depth shape: {depth.shape}  |  "
                f"RGB range: [{rgb.min():.2f}, {rgb.max():.2f}]  |  "
                f"Depth range: [{depth.min():.3f}, {depth.max():.3f}]"
            )

            if count == 1:
                print("[阶段2] 相机数据获取成功！")
                print("[阶段2] 继续运行以观察数据稳定性。\n")

    simulation_app.close()
    print("[阶段2] 测试结束。\n")

if __name__ == "__main__":
    main()
