#!/usr/bin/env python3
"""模块 4 场景：目标定位测试

Go2 + 红/蓝/绿三色目标 + RGB-D 相机。
保存一帧图片和深度图供 VLM 推理 + 3D 定位。

运行:
    cd /home/k/IsaacLab && conda deactivate
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/04_scene_with_targets.py --enable_cameras
"""

import argparse, os, numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="目标定位场景")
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

OUT = "/home/k/vlm-dog/output/stage4"
os.makedirs(OUT, exist_ok=True)

TARGETS = [
    {"name": "red_box",   "color": (1,0.1,0.1), "pos":(2.5, 0.5,0.5),"w":0.4},
    {"name": "blue_box",  "color": (0.1,0.3,1),  "pos":(2.5,-0.5,0.5),"w":0.4},
    {"name": "green_pole","color": (0.1,0.9,0.2), "pos":(3.0, 0,  0.3),"w":0.2},
]

@configclass
class TargetSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000, color=(0.75,)*3))
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam", update_period=0.1,
        height=480, width=640, data_types=["rgb","distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24, focus_distance=400,
            horizontal_aperture=20.955, clipping_range=(0.1,1e5)),
        offset=CameraCfg.OffsetCfg(pos=(0.35,0,0.05), rot=(0.5,-0.5,0.5,-0.5), convention="ros"))

def spawn_targets():
    from pxr import UsdGeom, Gf, Sdf, UsdShade
    stage = sim_utils.get_current_stage()
    for t in TARGETS:
        p = f"/World/Targets/{t['name']}"
        c = UsdGeom.Cube.Define(stage, p); c.GetSizeAttr().Set(t["w"])
        m = Gf.Matrix4d(); m.SetTranslateOnly(Gf.Vec3d(*t["pos"])); c.MakeMatrixXform().Set(m)
        c.GetDisplayColorAttr().Set([Gf.Vec3f(*t["color"])])
        print(f"[场景] {t['name']} @ {t['pos']} 色{t['color']}")

def main():
    print("="*56); print("模块4: 目标定位场景"); print("="*56)
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([4,2,3],[1.5,0,0.3])
    spawn_targets()
    scene = InteractiveScene(TargetSceneCfg(num_envs=1, env_spacing=2))
    sim.reset()
    c=0; done=False
    print("[模块4] 运行中，200步后保存图片...\n")
    while sim_app.is_running() and not done:
        scene["robot"].set_joint_position_target(scene["robot"].data.default_joint_pos)
        scene.write_data_to_sim(); sim.step(); c+=1; scene.update(sim.get_physics_dt())
        if c==200:
            rgb=scene["camera"].data.output["rgb"][0,...,:3].cpu().numpy().astype("uint8")
            d=scene["camera"].data.output["distance_to_image_plane"][0,...,0].cpu().numpy()
            from PIL import Image as P; P.fromarray(rgb).save(f"{OUT}/scene_rgb.png")
            np.save(f"{OUT}/scene_depth.npy", d)
            print(f"[模块4] ✅ 保存完成 scene_rgb.png, scene_depth.npy"); done=True
    sim_app.close()

if __name__=="__main__": main()
