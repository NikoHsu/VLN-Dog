#!/usr/bin/env python3
"""临时探针：测量 Go2 不同站立关节目标下的稳定机身高度。"""

import argparse
import os
import sys
import threading

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--settle-steps", type=int, default=100)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402


@configclass
class ProbeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


def main():
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    )
    scene = InteractiveScene(ProbeSceneCfg(num_envs=1, env_spacing=5.0))
    sim.reset()
    robot = scene["robot"]
    scene.update(sim.get_physics_dt())
    joint_names = list(robot.data.joint_names)
    targets = [
        (0.8, 1.0, -1.5),
        (0.8, 1.0, -1.3),
        (0.8, 1.0, -1.2),
        (0.7, 0.9, -1.4),
        (0.7, 0.9, -1.2),
        (0.6, 0.8, -1.1),
        (0.6, 0.8, -1.0),
        (0.5, 0.7, -0.9),
        (0.9, 1.1, -1.5),
        (0.7, 0.7, -1.5),
        (0.9, 0.9, -1.5),
    ]
    root_pose = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], device=robot.device)
    zero_velocity = torch.zeros((1, 6), device=robot.device)
    for front_thigh, rear_thigh, calf in targets:
        target = robot.data.default_joint_pos.clone()
        for index, name in enumerate(joint_names):
            if name.startswith("FL_") or name.startswith("FR_"):
                if name.endswith("thigh_joint"):
                    target[0, index] = front_thigh
                elif name.endswith("calf_joint"):
                    target[0, index] = calf
            if name.startswith("RL_") or name.startswith("RR_"):
                if name.endswith("thigh_joint"):
                    target[0, index] = rear_thigh
                elif name.endswith("calf_joint"):
                    target[0, index] = calf
        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(zero_velocity)
        robot.write_joint_state_to_sim(target, torch.zeros_like(target))
        robot.set_joint_position_target(target)
        for _ in range(args_cli.settle_steps):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
        z = float(robot.data.root_pose_w[0, 2].detach().cpu())
        upright = float(-robot.data.projected_gravity_b[0, 2].detach().cpu())
        foot_ids = [i for i, name in enumerate(robot.body_names) if name.endswith("_foot")]
        feet = robot.data.body_pos_w[0, foot_ids].detach().cpu()
        print(
            f"front_thigh={front_thigh:.2f} rear_thigh={rear_thigh:.2f} calf={calf:.2f} "
            f"height={z:.3f} upright={upright:.3f} "
            f"foot_z=[{feet[:, 2].min():.3f},{feet[:, 2].max():.3f}] "
            f"foot_x=[{feet[:, 0].min():.3f},{feet[:, 0].max():.3f}]"
        )
    sys.stdout.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(0)


if __name__ == "__main__":
    main()
