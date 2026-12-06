#!/usr/bin/env python3
"""模块5 场景：Hospital(本地) + Go2 + RGB-D 相机

运行:
    cd /home/k/IsaacLab && CONDA_PREFIX= CONDA_DEFAULT_ENV= \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/05_hospital_scene.py --enable_cameras
"""

import argparse, os, numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hospital 场景")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

if not args_cli.enable_cameras:
    print("需要 --enable_cameras"); sim_app.close(); import sys; sys.exit(1)

import torch, isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

HOSPITAL_USD = "/home/k/vlm-dog/assets/hospital_local.usda"
OUT = "/home/k/vlm-dog/output/stage5"
os.makedirs(OUT, exist_ok=True)


@configclass
class HospitalSceneCfg(InteractiveSceneCfg):
    hospital = AssetBaseCfg(
        prim_path="/World/Hospital",
        spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
        update_period=0.1, height=480, width=640,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24, focus_distance=400,
            horizontal_aperture=20.955, clipping_range=(0.1, 1e5)
        ),
        offset = CameraCfg.OffsetCfg(
            pos=(0.35, 0, 0.05), rot=(0.5, -0.5, 0.5, -0.5), convention="ros"
        ),
    )


def main():
    print("=" * 56)
    print("模块5 场景: Hospital(本地) + Go2")
    print("=" * 56)
    print(f"[场景] {HOSPITAL_USD}")

    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[8, 8, 8], target=[0, 0, 1.5])

    scene_cfg = HospitalSceneCfg(num_envs=1, env_spacing=5)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    c = 0; done = False
    print("[模块5] 场景就绪。200 步后保存图片。\n")

    while sim_app.is_running() and not done:
        scene["robot"].set_joint_position_target(
            scene["robot"].data.default_joint_pos
        )
        scene.write_data_to_sim()
        sim.step(); c += 1
        scene.update(sim.get_physics_dt())

        if c == 200:
            rgb = scene["camera"].data.output["rgb"][0,...,:3].cpu().numpy().astype("uint8")
            d = scene["camera"].data.output["distance_to_image_plane"][0,...,0].cpu().numpy()
            from PIL import Image as P
            P.fromarray(rgb).save(f"{OUT}/hospital_rgb.png")
            np.save(f"{OUT}/hospital_depth.npy", d)
            print(f"[模块5] ✅ {OUT}/hospital_rgb.png, depth.npy")
            done = True

    sim_app.close()


if __name__ == "__main__":
    main()
