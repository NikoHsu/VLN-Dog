#!/usr/bin/env python3
"""阶段 7: VLM -> 目标定位 -> A* + DWA -> Go2 policy 端到端导航。

运行:
    cd /home/k/IsaacLab && CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/07_end_to_end_navigation.py \
        --headless --enable_cameras --instruction "去红色箱子旁边"

多颜色:
    --instruction "去蓝色箱子旁边" --target 9 0 0.45 --target-color blue \
        --decoy 7 -1.5 red --decoy 11 4 green
"""

import argparse
import json
import math
import os
import queue
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

from isaaclab.app import AppLauncher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

HOSPITAL_USD = str(PROJECT_ROOT / "assets/hospital_local.usda")
ROBOT_CONFIG = PROJECT_ROOT / "config/robots.yaml"
DEFAULT_MAP = PROJECT_ROOT / "output/stage5/hospital_grid.npy"
DEFAULT_META = PROJECT_ROOT / "output/stage5/hospital_grid_meta.json"
CONFIG_PATH = PROJECT_ROOT / "config/navigation.yaml"
VLM_CONFIG = PROJECT_ROOT / "config/vlm.yaml"
VLM_SCRIPT = PROJECT_ROOT / "scripts/07_query_vlm.py"
VLM_PYTHON = Path("/home/k/miniconda3/envs/vlm_env/bin/python")
VOICE_CONFIG = PROJECT_ROOT / "config/voice.yaml"
VOICE_WORKER = PROJECT_ROOT / "scripts/10_asr_worker.py"
TTS_WORKER = PROJECT_ROOT / "scripts/12_tts_worker.py"
DEFAULT_DESTINATIONS = PROJECT_ROOT / "config/destinations.yaml"
OUTPUT_DIR = PROJECT_ROOT / "output/stage7"
ACTIVE_ROBOT_PROFILE = None
VLM_CLIENT = None
VLM_REGISTERED_TARGET_MAX_ERROR_M = 3.0


def parse_args():
    parser = argparse.ArgumentParser(description="VLM + Go2 端到端导航")
    parser.add_argument("--instruction", default="去红色箱子旁边")
    parser.add_argument(
        "--robot",
        choices=("go2", "spot"),
        default="go2",
        help="选择机器人 profile，资产/策略/动作缩放/步长由 config/robots.yaml 提供",
    )
    parser.add_argument("--robot-config", type=Path, default=ROBOT_CONFIG)
    parser.add_argument(
        "--mission",
        type=Path,
        default=None,
        help="固定多目标任务 YAML；配置会覆盖 scene 中的起点、指令、目标与干扰物",
    )
    parser.add_argument("--start", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
    parser.add_argument(
        "--start-yaw-deg",
        type=float,
        default=0.0,
        help="机器人初始朝向，单位度；0 为世界 +X，90 为 +Y",
    )
    parser.add_argument("--target", nargs=3, type=float, default=(7.0, 1.5, 0.45), metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--target-color",
        choices=("red", "blue", "green", "yellow"),
        default=None,
        help="目标颜色；缺省时从指令推断，仍无法推断则使用 red",
    )
    parser.add_argument(
        "--decoy",
        nargs=3,
        action="append",
        default=[],
        metavar=("X", "Y", "COLOR"),
        help="额外生成不同颜色的干扰箱子，可重复传入",
    )
    parser.add_argument("--target-size", type=float, default=0.8)
    parser.add_argument("--scan-angles-deg", nargs="+", type=float, default=(0.0, 90.0, 180.0, 270.0))
    parser.add_argument("--standoff", type=float, default=0.9)
    parser.add_argument("--goal-tolerance", type=float, default=0.35)
    parser.add_argument(
        "--voice-arrival-tolerance",
        type=float,
        default=0.55,
        help="语音导航到达判定距离；Spot 策略停车会滑行，过小容易在终点前反复重规划",
    )
    parser.add_argument("--max-control-steps", type=int, default=500)
    parser.add_argument("--max-zero-steps", type=int, default=20)
    parser.add_argument(
        "--stall-window-steps",
        type=int,
        default=50,
        help="连续多少控制步没有明显接近停靠点后尝试重规划；0 表示关闭",
    )
    parser.add_argument(
        "--min-progress-m",
        type=float,
        default=0.10,
        help="判定有进展所需的最短接近距离",
    )
    parser.add_argument(
        "--max-replan-attempts",
        type=int,
        default=2,
        help="导航停滞或 DWA 连续零速时最多改停靠点重规划次数",
    )
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument(
        "--policy-joint-order",
        choices=("source", "physx"),
        default="physx",
        help="source=Newton 按腿分组顺序；physx=Isaac Lab 按关节类型分组顺序",
    )
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_META)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--vlm-python", type=Path, default=VLM_PYTHON)
    parser.add_argument("--vlm-result", type=Path, default=None)
    parser.add_argument(
        "--voice-enable",
        action="store_true",
        help="启动本地 ASR worker，导航过程中允许语音/文本切换固定目的地",
    )
    parser.add_argument(
        "--voice-semantic",
        dest="semantic",
        action="store_true",
        help="完全跳过扫描/VLM，启动后等待语音目的地并直接导航",
    )
    parser.add_argument(
        "--voice-only",
        dest="semantic",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--voice-vlm",
        action="store_true",
        help="语音启动，随后转动扫描并用 VLM 定位目标（不使用固定目的地坐标）",
    )
    parser.add_argument(
        "--voice-reply",
        action="store_true",
        help="用本地 Piper TTS 播报导航确认、到达和错误提示",
    )
    parser.add_argument(
        "--vlm-instance-tolerance",
        type=float,
        default=VLM_REGISTERED_TARGET_MAX_ERROR_M,
        help="VLM 候选与注册实例真值的最大允许误差；超过则拒绝该候选",
    )
    parser.add_argument(
        "--voice-source",
        choices=("microphone", "text", "replay"),
        default="microphone",
        help="microphone=arecord 录音；text=stdin 输入；replay=转写测试 WAV",
    )
    parser.add_argument("--voice-audio", type=Path, default=None, help="replay 模式音频文件")
    parser.add_argument("--voice-config", type=Path, default=VOICE_CONFIG)
    parser.add_argument("--voice-destinations", type=Path, default=DEFAULT_DESTINATIONS)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--no-target", action="store_true")
    parser.add_argument(
        "--hospital-materials",
        choices=("realistic", "neutral", "original"),
        default="original",
        help="original=全部原厂材质（默认）；realistic=结构程序材质+家具原厂；neutral=纯灰背景",
    )
    parser.add_argument(
        "--keep-hospital-materials",
        action="store_true",
        help="已弃用，等价于 --hospital-materials original",
    )
    parser.add_argument(
        "--control-mode",
        choices=("auto", "hybrid", "keyboard"),
        default="auto",
        help="auto=DWA 自动导航；hybrid=方向键覆盖 DWA；keyboard=仅方向键控制",
    )
    parser.add_argument("--keyboard-forward-speed", type=float, default=0.5)
    parser.add_argument("--keyboard-lateral-speed", type=float, default=0.3)
    parser.add_argument("--keyboard-yaw-speed", type=float, default=0.8)
    parser.add_argument(
        "--keyboard-max-seconds",
        type=float,
        default=0.0,
        help="keyboard 模式最长运行秒数；0 表示一直运行到按 ESC",
    )
    parser.add_argument(
        "--max-linear-vel",
        type=float,
        default=None,
        help="覆盖 navigation.yaml 的最大线速度，建议 0.4-0.6 m/s",
    )
    parser.add_argument("--max-angular-vel", type=float, default=0.8)
    parser.add_argument("--command-accel", type=float, default=1.2, help="线速度指令最大加速度 m/s^2")
    parser.add_argument("--lateral-accel", type=float, default=1.0, help="横移指令最大加速度 m/s^2")
    parser.add_argument("--yaw-accel", type=float, default=3.0, help="角速度指令最大角加速度 rad/s^2")
    parser.add_argument(
        "--camera-mode",
        choices=("follow-bound", "follow-dynamic"),
        default="follow-bound",
        help="follow-bound=相机 prim 挂在 Go2 base 上；follow-dynamic=每帧重设视口",
    )
    parser.add_argument("--camera-distance", type=float, default=None)
    parser.add_argument("--camera-height", type=float, default=None)
    parser.add_argument("--camera-side", type=float, default=None)
    parser.add_argument("--camera-lookahead", type=float, default=None)
    parser.add_argument("--camera-look-height", type=float, default=None)
    parser.add_argument(
        "--no-enhanced-render",
        action="store_true",
        help="关闭环境光遮蔽和反射，降低 GPU 压力",
    )
    parser.add_argument(
        "--profile-timings",
        action="store_true",
        help="记录策略推理、仿真写入、物理步进和状态同步的分段耗时",
    )
    parser.add_argument(
        "--nav-state-update",
        choices=("scene", "robot"),
        default="robot",
        help="导航循环每步更新整个场景或仅更新机器人状态；robot 更快，scene 用于在线传感器/动态物体",
    )
    parser.add_argument("--safety-dilation", type=int, default=None)
    parser.add_argument("--settle-steps", type=int, default=None)
    parser.add_argument("--policy-warmup-steps", type=int, default=100)
    parser.add_argument("--stop-policy-steps", type=int, default=120)
    parser.add_argument(
        "--stand-steps",
        type=int,
        default=80,
        help="停车后平滑恢复到默认站姿的策略步数；每步 0.02 s",
    )
    parser.add_argument(
        "--gui-initial-wait",
        type=float,
        default=1.0,
        help="GUI 模式下开始扫描前保留观察画面的秒数",
    )
    parser.add_argument(
        "--gui-angle-wait",
        type=float,
        default=1.0,
        help="GUI 模式下每个扫描视角采集后停留的秒数",
    )
    parser.add_argument(
        "--no-gui-hold",
        action="store_true",
        help="GUI 模式结束时不再等待回车，直接关闭窗口",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


args_cli = parse_args()
if args_cli.semantic and args_cli.voice_vlm:
    print("[错误] --voice-semantic 与 --voice-vlm 不能同时使用")
    raise SystemExit(2)
if args_cli.semantic or args_cli.voice_vlm:
    args_cli.voice_enable = True
    if args_cli.semantic and args_cli.inspect_only:
        print("[错误] --voice-semantic 与 --inspect-only 不能同时使用")
        raise SystemExit(2)
if args_cli.voice_reply and not args_cli.voice_enable:
    print("[错误] --voice-reply 需要配合 --voice-semantic、--voice-vlm 或 --voice-enable")
    raise SystemExit(2)
app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

if not args_cli.enable_cameras:
    print("[错误] 阶段 7 必须加 --enable_cameras")
    sim_app.close()
    sys.exit(1)
if args_cli.control_mode != "auto" and args_cli.headless:
    print("[错误] keyboard/hybrid 模式需要 GUI 和键盘输入，请去掉 --headless")
    sim_app.close()
    sys.exit(1)
if args_cli.keep_hospital_materials:
    args_cli.hospital_materials = "original"
if args_cli.voice_arrival_tolerance <= 0.0:
    print("[错误] --voice-arrival-tolerance 必须大于 0")
    sim_app.close()
    sys.exit(1)
if args_cli.vlm_instance_tolerance <= 0.0:
    print("[错误] --vlm-instance-tolerance 必须大于 0")
    sim_app.close()
    sys.exit(1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # noqa: E402
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from isaaclab.utils.math import convert_camera_frame_orientation_convention  # noqa: E402
from isaaclab_assets.robots.spot import SPOT_CFG  # noqa: E402
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # noqa: E402
from isaacsim.core.utils.viewports import set_active_viewport_camera  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

from vlm_dog.control import (  # noqa: E402
    GO2_POLICY_JOINT_NAMES,
    LocomotionController,
    RobotProfile,
    get_robot_profile,
)
from vlm_dog.navigation.global_planner import AStarPlanner  # noqa: E402
from vlm_dog.navigation.local_planner import DWAParams, DWAPlanner  # noqa: E402
from vlm_dog.navigation.recovery import (  # noqa: E402
    NavigationProgressMonitor,
    plan_pose_recovery_route,
    plan_recovery_route,
    plan_target_standoff_route,
)
from vlm_dog.perception import (  # noqa: E402
    bbox_is_reliable,
    camera_to_world,
    is_registered_target_match,
    locate_target_from_bbox,
    normalize_bbox,
    standoff_point,
)
from vlm_dog.tasks.execution import (  # noqa: E402
    plan_mission_goal_route,
    select_reachable_mission_goal,
)
from vlm_dog.tasks.destinations import (  # noqa: E402
    DestinationNotFoundError,
    DestinationRegistry,
    destination_waypoint,
    is_stop_command,
    nearest_instance_to,
    select_nearest_reachable_instance,
)
from vlm_dog.tasks.mission import (  # noqa: E402
    MissionGoal,
    MissionScene,
    MissionSpec,
    load_mission,
)
from vlm_dog.voice import TtsService, VoiceCommandService  # noqa: E402


@configclass
class EndToEndBaseSceneCfg(InteractiveSceneCfg):
    hospital = AssetBaseCfg(
        prim_path="/World/Hospital",
        spawn=sim_utils.UsdFileCfg(usd_path=HOSPITAL_USD),
    )


def build_camera_cfg(profile: RobotProfile) -> CameraCfg:
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{profile.camera_parent}/front_cam",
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
            pos=profile.camera_pos,
            rot=profile.camera_rot,
            convention="ros",
        ),
    )


def build_scene_cfg(robot_cfg: ArticulationCfg, camera_cfg: CameraCfg):
    @configclass
    class EndToEndSceneCfg(EndToEndBaseSceneCfg):
        robot: ArticulationCfg = robot_cfg
        camera = camera_cfg

    return EndToEndSceneCfg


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
    return float(position[0]), float(position[1]), float(position[2]), float(yaw), float(upright)


def _normalize(vector):
    length = math.sqrt(sum(value * value for value in vector))
    if length < 1e-9:
        return tuple(0.0 for _ in vector)
    return tuple(value / length for value in vector)


def _cross(first, second):
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _matrix_to_quaternion(right, up, back):
    """把相机局部基向量转换为 (w, x, y, z) 四元数。"""
    m00, m01, m02 = right[0], up[0], back[0]
    m10, m11, m12 = right[1], up[1], back[1]
    m20, m21, m22 = right[2], up[2], back[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (
            0.25 * scale,
            (m21 - m12) / scale,
            (m02 - m20) / scale,
            (m10 - m01) / scale,
        )
    if m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        return (
            (m21 - m12) / scale,
            0.25 * scale,
            (m01 + m10) / scale,
            (m02 + m20) / scale,
        )
    if m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        return (
            (m02 - m20) / scale,
            (m01 + m10) / scale,
            0.25 * scale,
            (m12 + m21) / scale,
        )
    scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
    return (
        (m10 - m01) / scale,
        (m02 + m20) / scale,
        (m12 + m21) / scale,
        0.25 * scale,
    )


def _find_robot_base_path(robot):
    parent_names = []
    if ACTIVE_ROBOT_PROFILE is not None:
        parent_names.append(ACTIVE_ROBOT_PROFILE.camera_parent)
    parent_names.extend(["base", "body"])
    stage = sim_utils.get_current_stage()
    root_candidates = []
    try:
        root_candidates.extend(str(path) for path in robot.root_physx_view.prim_paths)
    except Exception:
        pass
    root_candidates.append("/World/envs/env_0/Robot")
    for root_path in root_candidates:
        for parent_name in parent_names:
            base_path = f"{root_path.rstrip('/')}/{parent_name}"
            if stage.GetPrimAtPath(base_path).IsValid():
                return base_path
        root_prim = stage.GetPrimAtPath(root_path)
        if root_prim.IsValid():
            for prim in Usd.PrimRange(root_prim):
                if prim.GetName() in parent_names:
                    return str(prim.GetPath())
    raise RuntimeError(f"找不到机器人相机父刚体 prim: {parent_names}")


def setup_follow_camera(robot, sim):
    """在机器人主体刚体下创建 USD 相机，并把活动视口永久绑定到它。"""
    base_path = _find_robot_base_path(robot)
    camera_path = f"{base_path}/FollowCam"
    stage = sim_utils.get_current_stage()
    camera_prim = stage.GetPrimAtPath(camera_path)
    if not camera_prim.IsValid():
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.GetFocalLengthAttr().Set(24.0)
        camera.GetHorizontalApertureAttr().Set(20.955)
        camera.GetVerticalApertureAttr().Set(15.2908)
        camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 1000.0))
        camera_prim = camera.GetPrim()

    parent_name = (
        ACTIVE_ROBOT_PROFILE.camera_parent if ACTIVE_ROBOT_PROFILE is not None else "base"
    )
    body_ids, _ = robot.find_bodies(parent_name)
    if not body_ids and parent_name != "base":
        body_ids, _ = robot.find_bodies("base")
    if not body_ids and parent_name != "body":
        body_ids, _ = robot.find_bodies("body")
    if not body_ids:
        raise RuntimeError(f"机器人数据中找不到相机父刚体: {parent_name}")
    base_position = robot.data.body_pos_w[0, body_ids[0]].detach().cpu().tolist()
    base_quat_xyz = robot.data.body_quat_w[0, body_ids[0]].detach().cpu().tolist()
    base_quat = Gf.Quatd(base_quat_xyz[0], Gf.Vec3d(*base_quat_xyz[1:]))

    x, y, z, yaw, _ = get_pose(robot)
    forward = (math.cos(yaw), math.sin(yaw))
    left = (-math.sin(yaw), math.cos(yaw))
    eye_world = Gf.Vec3d(
        x - args_cli.camera_distance * forward[0] + args_cli.camera_side * left[0],
        y - args_cli.camera_distance * forward[1] + args_cli.camera_side * left[1],
        z + args_cli.camera_height,
    )
    target_world = Gf.Vec3d(
        x + args_cli.camera_lookahead * forward[0],
        y + args_cli.camera_lookahead * forward[1],
        z + args_cli.camera_look_height,
    )
    world_quat = Gf.Matrix4d().SetLookAt(eye_world, target_world, Gf.Vec3d(0, 0, 1))
    world_quat = world_quat.GetInverse().ExtractRotation().GetQuat()
    base_inverse = base_quat.GetInverse()
    local_quat = base_inverse * world_quat
    local_eye = base_inverse.Transform(eye_world - Gf.Vec3d(*base_position))

    xformable = UsdGeom.Xformable(camera_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(local_eye)
    xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(local_quat)

    set_active_viewport_camera(camera_path)
    for _ in range(3):
        sim.render()
    print(f"[相机] 视口已绑定到 {camera_path}（随机器人 {parent_name} 刚体运动）")
    return camera_path


def update_follow_camera(robot, sim):
    """follow-dynamic 的兼容路径；follow-bound 由 USD 父刚体自动带动。"""
    if args_cli.headless or args_cli.camera_mode == "follow-bound":
        return
    x, y, z, yaw, _ = get_pose(robot)
    forward = (math.cos(yaw), math.sin(yaw))
    left = (-math.sin(yaw), math.cos(yaw))
    eye = (
        x - args_cli.camera_distance * forward[0] + args_cli.camera_side * left[0],
        y - args_cli.camera_distance * forward[1] + args_cli.camera_side * left[1],
        z + args_cli.camera_height,
    )
    target = (
        x + args_cli.camera_lookahead * forward[0],
        y + args_cli.camera_lookahead * forward[1],
        z + args_cli.camera_look_height,
    )
    sim.set_camera_view(eye=eye, target=target)


def gui_wait(sim, seconds, label):
    if args_cli.headless or seconds <= 0.0:
        return
    print(f"[GUI] {label}，保留画面 {seconds:.1f}s")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and sim_app.is_running():
        # sim.render() 会临时关闭 timeline playback，只刷新 UI/视口，不推进物理。
        sim.render()
        time.sleep(1.0 / 60.0)


def save_viewport_snapshot(sim, output_path, label):
    """保存活动视口截图，用于确认跟随相机和渲染效果。"""
    if args_cli.headless:
        return None
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        viewport = get_active_viewport()
        if viewport is None:
            print(f"[截图] 跳过 {label}: 当前没有活动视口")
            return None
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            output_path.unlink()
        capture_viewport_to_file(viewport, file_path=str(output_path), is_hdr=False)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            sim.render()
            if output_path.exists() and output_path.stat().st_size > 0:
                print(f"[截图] {label} -> {output_path}")
                return output_path
            time.sleep(1.0 / 60.0)
        print(f"[截图] {label} 超时，未生成文件")
    except Exception as error:
        print(f"[截图] {label} 失败: {error}")
    return None


def hold_gui_window(sim):
    if args_cli.headless or args_cli.no_gui_hold:
        return
    print("[GUI] 窗口保持打开；按 Enter 关闭并退出")
    try:
        while sim_app.is_running():
            if select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                break
            sim.render()
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass


def create_keyboard(device, exit_state):
    keyboard = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.keyboard_forward_speed,
            v_y_sensitivity=args_cli.keyboard_lateral_speed,
            omega_z_sensitivity=args_cli.keyboard_yaw_speed,
            sim_device=str(device),
        )
    )
    keyboard.add_callback("ESCAPE", lambda: exit_state.__setitem__("requested", True))
    keyboard.reset()
    print("[键盘] ↑/↓ 前后 | ←/→ 横移 | Z/X 转向 | L 清零 | ESC 退出")
    print("[键盘] 请先点击 Isaac Sim 视口，让窗口获得键盘焦点")
    return keyboard


def read_keyboard_command(keyboard):
    command = keyboard.advance()
    if hasattr(command, "detach"):
        command = command.detach().cpu().tolist()
    return float(command[0]), float(command[1]), float(command[2])


def pace_control_step(started_at, control_dt):
    if args_cli.headless:
        return
    remaining = control_dt - (time.monotonic() - started_at)
    if remaining > 0.0:
        time.sleep(remaining)


def run_keyboard_teleop(controller, keyboard, keyboard_state, robot, scene, sim, control_dt):
    """仅键盘遥操作，不调用 VLM/A*，按 ESC 退出。"""
    print("[模式] keyboard：纯键盘遥操作，按 ESC 退出")
    policy_substeps = int(round(0.02 / sim.get_physics_dt()))
    policy_steps_per_control = max(1, int(round(control_dt / 0.02)))
    start_x, start_y, _, _, _ = get_pose(robot)
    actual_path = []
    heights = []
    upright_values = []
    started = time.monotonic()
    failure_reason = None
    steps = 0

    while sim_app.is_running() and not keyboard_state["requested"]:
        if args_cli.keyboard_max_seconds > 0.0 and time.monotonic() - started >= args_cli.keyboard_max_seconds:
            break
        step_started = time.monotonic()
        linear_vel, lateral_vel, angular_vel = read_keyboard_command(keyboard)
        x, y, z, _, upright = get_pose(robot)
        actual_path.append((x, y))
        heights.append(z)
        upright_values.append(upright)
        if upright < 0.35 or z < 0.08:
            failure_reason = f"机器人失稳: height={z:.2f}, upright={upright:.2f}"
            break

        controller.send_command(linear_vel, angular_vel, lateral_vel=lateral_vel)
        for _ in range(policy_steps_per_control):
            policy_step(controller, robot, scene, sim, policy_substeps)
        sim.render()
        if steps % 10 == 0:
            print(
                f"[键盘] step={steps:04d} pose=({x:5.2f},{y:5.2f}) "
                f"cmd=({linear_vel:4.2f},{lateral_vel:4.2f},{angular_vel:4.2f})"
            )
        steps += 1
        pace_control_step(step_started, control_dt)

    controller.stop()
    for _ in range(args_cli.stop_policy_steps):
        policy_step(controller, robot, scene, sim, policy_substeps)
    posture_height_before_stand = get_pose(robot)[2]
    recover_default_stance(
        robot,
        scene,
        sim,
        args_cli.stand_steps,
        substeps=policy_substeps,
    )

    final_x, final_y, final_z, _, final_upright = get_pose(robot)
    traveled = math.hypot(final_x - start_x, final_y - start_y)
    metrics = {
        "mode": "keyboard",
        "success": failure_reason is None,
        "failure_reason": failure_reason,
        "control_steps": steps,
        "travel_distance_m": traveled,
        "final_pose_xy": [final_x, final_y],
        "final_height_m": final_z,
        "posture_height_before_stand_m": posture_height_before_stand,
        "min_height_m": min(heights) if heights else final_z,
        "min_upright": min(upright_values) if upright_values else final_upright,
        "keyboard_forward_speed": args_cli.keyboard_forward_speed,
        "keyboard_lateral_speed": args_cli.keyboard_lateral_speed,
        "keyboard_yaw_speed": args_cli.keyboard_yaw_speed,
    }
    metrics_path = args_cli.output_dir / "keyboard_teleop_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    np.save(args_cli.output_dir / "keyboard_teleop_trajectory.npy", np.asarray(actual_path))
    print(
        f"[键盘结果] 位移={traveled:.2f}m, 最低高度={metrics['min_height_m']:.2f}m, "
        f"最低直立度={metrics['min_upright']:.2f}, 输出={metrics_path}"
    )
    save_viewport_snapshot(
        sim,
        args_cli.output_dir / "gui_keyboard_final.png",
        "键盘遥操作结束视角",
    )
    if failure_reason:
        print(f"[键盘失败] {failure_reason}")
    return keyboard_state["requested"] or failure_reason is not None


def path_length(path):
    return sum(
        math.hypot(path[index][0] - path[index - 1][0], path[index][1] - path[index - 1][1])
        for index in range(1, len(path))
    )


def normalize_scan_order(angles):
    """把最接近初始朝向 0° 的视角放第一，规避相机子变换首帧滞后。"""
    values = list(angles)
    if not values:
        return values
    first = min(range(len(values)), key=lambda index: abs(wrap_angle(math.radians(values[index]))))
    return [values[first]] + values[:first] + values[first + 1 :]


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


def set_root_pose(robot, x, y, z, yaw):
    qw, qx, qy, qz = yaw_to_quaternion(yaw)
    pose = torch.tensor([[x, y, z, qw, qx, qy, qz]], dtype=torch.float32, device=robot.device)
    velocity = torch.zeros((1, 6), dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(velocity)


def anchor_root_xy(robot, anchor_xy):
    """只固定机身的水平位置，允许恢复站姿时自然升高。"""
    pose = robot.data.root_pose_w.clone()
    velocity = robot.data.root_vel_w.clone()
    pose[:, 0] = float(anchor_xy[0])
    pose[:, 1] = float(anchor_xy[1])
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(velocity)


def policy_step(
    controller,
    robot,
    scene,
    sim,
    substeps,
    timings=None,
    state_update="scene",
):
    started_at = time.perf_counter()
    controller.act()
    if timings is not None:
        timings["controller_act_s"] += time.perf_counter() - started_at
        timings["policy_calls"] += 1
    for _ in range(substeps):
        started_at = time.perf_counter()
        scene.write_data_to_sim()
        if timings is not None:
            timings["write_data_to_sim_s"] += time.perf_counter() - started_at

        started_at = time.perf_counter()
        # 物理子步只需要推进 PhysX；默认 render=True 会每 5 ms 刷新整个 Kit/RTX
        # app，导致一个 0.1 s 控制周期额外渲染 20 次。GUI 在控制循环末尾统一
        # 调用 sim.render()，扫描相机则通过 refresh_camera() 显式刷新。
        sim.step(render=False)
        if timings is not None:
            timings["sim_step_s"] += time.perf_counter() - started_at

        started_at = time.perf_counter()
        if state_update == "robot":
            robot.update(sim.get_physics_dt())
        else:
            scene.update(sim.get_physics_dt())
        if timings is not None:
            timings["state_update_s"] += time.perf_counter() - started_at
            timings["physics_steps"] += 1


DISPLAY_STANCE_CALF_POS = -1.3


def display_stance_target(robot):
    """返回当前机器人 profile 的展示站立关节目标。"""
    target = robot.data.default_joint_pos.clone()
    overrides = (
        ACTIVE_ROBOT_PROFILE.stance_overrides
        if ACTIVE_ROBOT_PROFILE is not None
        else (("calf_joint", DISPLAY_STANCE_CALF_POS),)
    )
    for suffix, value in overrides:
        joint_ids = [
            index
            for index, name in enumerate(robot.data.joint_names)
            if name.endswith(suffix)
        ]
        if joint_ids:
            target[:, joint_ids] = value
    return target


def hold_default_stance(robot, scene, sim, policy_steps, substeps=4, anchor_xy=None):
    """保持展示站立关节目标，不调用策略。"""
    target = display_stance_target(robot)
    for _ in range(max(0, int(policy_steps))):
        robot.set_joint_position_target(target)
        for _ in range(substeps):
            scene.write_data_to_sim()
            # 保持姿态只推进物理；视口由调用方在需要展示/截图时统一刷新。
            # 默认 render=True 会让每个 5 ms 子步都刷新 Kit/RTX。
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
            if anchor_xy is not None:
                anchor_root_xy(robot, anchor_xy)


def recover_default_stance(robot, scene, sim, policy_steps, substeps=4, anchor_xy=None):
    """用平滑插值从当前姿态过渡到展示站姿，避免突然弹起或关节冲击。"""
    start = robot.data.joint_pos.clone()
    goal = display_stance_target(robot)
    steps = max(1, int(policy_steps))
    for index in range(steps):
        alpha = (index + 1) / steps
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        target = start + (goal - start) * alpha
        robot.set_joint_position_target(target)
        for _ in range(substeps):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.get_physics_dt())
            if anchor_xy is not None:
                anchor_root_xy(robot, anchor_xy)
    hold_default_stance(
        robot,
        scene,
        sim,
        20,
        substeps=substeps,
        anchor_xy=anchor_xy,
    )


def stance_diagnostics(robot):
    """记录实际关节与展示目标误差、脚底高度，便于排查站姿恢复。"""
    target = display_stance_target(robot)
    joint_error = float((robot.data.joint_pos - target).abs().max().detach().cpu())
    foot_pattern = (
        ACTIVE_ROBOT_PROFILE.foot_body_pattern
        if ACTIVE_ROBOT_PROFILE is not None
        else ".*_foot"
    )
    foot_ids, _ = robot.find_bodies(foot_pattern)
    if not foot_ids:
        raise RuntimeError(f"找不到脚部刚体: {foot_pattern}")
    foot_min_z = float(robot.data.body_pos_w[0, foot_ids, 2].min().detach().cpu())
    root_height = get_pose(robot)[2]
    return {
        "root_height_m": root_height,
        "foot_min_z_m": foot_min_z,
        "root_foot_clearance_m": root_height - foot_min_z,
        "joint_target_max_error_rad": joint_error,
    }


def spawn_colored_box(target, size, color_name, prim_path):
    if color_name not in BOX_COLORS:
        raise ValueError(f"不支持的箱子颜色: {color_name}")
    config = sim_utils.CuboidCfg(
        size=(float(size), float(size), float(size)),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=BOX_COLORS[color_name],
            roughness=0.35,
        ),
        collision_props=None,
    )
    sim_utils.spawn_cuboid(prim_path, config, translation=tuple(float(value) for value in target))
    print(f"[场景] {color_name} 箱子 @ {tuple(target)}, size={size:.2f}m, prim={prim_path}")


HOSPITAL_MATERIALS = {
    "floor0": {"diffuse_color": (0.31, 0.30, 0.28), "roughness": 0.38, "metallic": 0.0},
    "floor1": {"diffuse_color": (0.37, 0.36, 0.33), "roughness": 0.42, "metallic": 0.0},
    "floor2": {"diffuse_color": (0.43, 0.41, 0.38), "roughness": 0.35, "metallic": 0.0},
    "wall0": {"diffuse_color": (0.62, 0.61, 0.58), "roughness": 0.82, "metallic": 0.0},
    "wall1": {"diffuse_color": (0.69, 0.68, 0.65), "roughness": 0.86, "metallic": 0.0},
    "wall2": {"diffuse_color": (0.76, 0.75, 0.72), "roughness": 0.78, "metallic": 0.0},
    "ceiling": {"diffuse_color": (0.62, 0.62, 0.60), "roughness": 0.9, "metallic": 0.0},
    "door": {"diffuse_color": (0.29, 0.28, 0.25), "roughness": 0.55, "metallic": 0.0},
    "glass": {"diffuse_color": (0.22, 0.24, 0.25), "roughness": 0.12, "metallic": 0.0},
    "metal": {"diffuse_color": (0.18, 0.19, 0.20), "roughness": 0.32, "metallic": 0.72},
    "stairs": {"diffuse_color": (0.43, 0.42, 0.39), "roughness": 0.62, "metallic": 0.0},
}
PROCEDURAL_HOSPITAL_CATEGORIES = (
    "floor0",
    "floor1",
    "floor2",
    "wall0",
    "wall1",
    "wall2",
    "ceiling",
    "door",
    "glass",
    "metal",
    "stairs",
)
HDRI_PATH = Path(
    "/home/k/.cache/ov/client/https/2ea79c030774d9bf92c8d17891a1d7e6462c275e4d881c5f6985fbd88dfe69af.hdr"
)


def hospital_material_category(prim_name):
    name = str(prim_name).lower()
    if "floor" in name:
        return "floor"
    if "roof" in name or "ceiling" in name:
        return "ceiling"
    if "window" in name or "glass" in name:
        return "glass"
    if "door" in name:
        return "door"
    if "stair" in name or "step" in name:
        return "stairs"
    if "metal" in name or "trim" in name or "rail" in name:
        return "metal"
    if "wall" in name or "panel" in name:
        return "wall"
    if any(
        keyword in name
        for keyword in (
            "chair",
            "desk",
            "cabinet",
            "table",
            "bed",
            "cart",
            "shelf",
            "sign",
            "frame",
            "monitor",
            "reception",
            "wheelchair",
            "drink",
        )
    ):
        return "furniture"
    if any(keyword in name for keyword in ("curtain", "sofa", "cushion", "cloth")):
        return "fabric"
    return "default"


def _stable_variant(name, count):
    return sum(ord(character) for character in str(name)) % count


def add_hospital_lighting():
    light_path = "/World/HospitalLighting/DomeLight"
    stage = sim_utils.get_current_stage()
    if stage.GetPrimAtPath(light_path).IsValid():
        return
    texture_file = str(HDRI_PATH) if HDRI_PATH.exists() else None
    sim_utils.spawn_light(
        light_path,
        sim_utils.DomeLightCfg(
            intensity=650.0,
            color=(1.0, 0.97, 0.92),
            texture_file=texture_file,
            visible_in_primary_ray=True,
        ),
    )
    sim_utils.spawn_light(
        "/World/HospitalLighting/Key",
        sim_utils.DistantLightCfg(intensity=900.0, color=(1.0, 0.96, 0.90), angle=8.0),
        orientation=(math.cos(math.radians(12.5)), math.sin(math.radians(12.5)), 0.0, 0.0),
    )
    for index, (x, y) in enumerate(((0.0, 0.0), (4.0, 0.0), (8.0, 0.0), (10.0, 2.5))):
        ceiling_light = UsdLux.RectLight.Define(stage, f"/World/HospitalLighting/Ceiling{index}")
        ceiling_light.CreateIntensityAttr(2200.0)
        ceiling_light.CreateWidthAttr(2.8)
        ceiling_light.CreateHeightAttr(1.2)
        ceiling_light.CreateColorAttr(Gf.Vec3f(1.0, 0.94, 0.86))
        UsdGeom.Xformable(ceiling_light.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(x, y, 2.65))
    print(f"[场景] 环境光: DomeLight + 方向光 + 4 盏顶灯, HDRI={'有' if texture_file else '无'}")


def add_hospital_floor_seams():
    """在地板上增加低对比度分格缝，避免大面积纯色地面看起来像未渲染。"""
    material_path = "/World/Looks/HospitalRealistic/floor_seam"
    sim_utils.spawn_preview_surface(
        material_path,
        sim_utils.PreviewSurfaceCfg(diffuse_color=(0.20, 0.19, 0.17), roughness=0.58),
    )
    seam_root = "/World/HospitalFloorSeams"
    stage = sim_utils.get_current_stage()
    if not stage.GetPrimAtPath(seam_root).IsValid():
        stage.DefinePrim(seam_root, "Xform")

    x_min, x_max, y_min, y_max = -30.0, 40.0, -10.0, 34.0
    z = 0.006
    line_width = 0.014
    line_height = 0.0025
    spacing = 2.0
    horizontal = sim_utils.CuboidCfg(
        size=(x_max - x_min, line_width, line_height),
        collision_props=None,
        visual_material=None,
    )
    vertical = sim_utils.CuboidCfg(
        size=(line_width, y_max - y_min, line_height),
        collision_props=None,
        visual_material=None,
    )
    count = 0
    y = y_min
    while y <= y_max + 1.0e-6:
        sim_utils.spawn_cuboid(
            f"{seam_root}/h{count:03d}",
            horizontal,
            translation=((x_min + x_max) * 0.5, y, z),
        )
        count += 1
        y += spacing
    x = x_min
    while x <= x_max + 1.0e-6:
        sim_utils.spawn_cuboid(
            f"{seam_root}/v{count:03d}",
            vertical,
            translation=(x, (y_min + y_max) * 0.5, z),
        )
        count += 1
        x += spacing
    sim_utils.bind_visual_material(seam_root, material_path, stronger_than_descendants=True)
    print(f"[场景] 地面分格缝: {count} 条（无碰撞，不影响导航）")


def realistic_hospital_materials():
    """给建筑结构绑定程序材质，家具保留医院原厂 MDL 表面。"""
    import carb

    stage = sim_utils.get_current_stage()
    asset_root = stage.GetPrimAtPath("/World/Hospital/hospital")
    if not asset_root.IsValid():
        asset_root = stage.GetPrimAtPath("/World/Hospital")
    if not asset_root.IsValid() or len(asset_root.GetChildren()) == 0:
        raise RuntimeError("医院 USD 中找不到可绑定材质的几何根节点")

    material_paths = {}
    for category in PROCEDURAL_HOSPITAL_CATEGORIES:
        values = HOSPITAL_MATERIALS[category]
        material_path = f"/World/Looks/HospitalRealistic/{category}"
        try:
            sim_utils.spawn_preview_surface(material_path, sim_utils.PreviewSurfaceCfg(**values))
        except ValueError:
            pass
        material_paths[category] = material_path

    groups = {category: [] for category in material_paths}
    preserved_original = 0
    for child in asset_root.GetChildren():
        category = hospital_material_category(child.GetName())
        if category in {"floor", "wall"}:
            category = f"{category}{_stable_variant(child.GetName(), 3)}"
        if category not in groups:
            preserved_original += 1
            continue
        groups[category].append(child.GetPath())

    UsdShade.MaterialBindingAPI.Apply(asset_root)
    bound_groups = 0
    for category, prim_paths in groups.items():
        if not prim_paths:
            continue
        collection_name = f"Hospital{category.title()}"
        collection = Usd.CollectionAPI.Apply(asset_root, collection_name)
        collection.CreateExpansionRuleAttr().Set(Usd.Tokens.expandPrims)
        collection.CreateIncludesRel().SetTargets(prim_paths)
        binding = asset_root.CreateRelationship(f"material:binding:collection:{collection_name}")
        binding.SetTargets([collection.GetCollectionPath(), material_paths[category]])
        binding.SetMetadata("bindMaterialAs", UsdShade.Tokens.strongerThanDescendants)
        bound_groups += 1
        sample_material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(prim_paths[0])).ComputeBoundMaterial()
        resolved = str(sample_material.GetPath()) if sample_material else "<未解析>"
        print(f"[材质] {category:8s}: {len(prim_paths):3d} 个部件, 绑定={resolved}")

    if bound_groups == 0:
        carb.log_warn("医院材质分类为空，退回统一中性材质")
        neutralize_hospital_materials()
        return
    add_hospital_lighting()
    add_hospital_floor_seams()
    print(
        f"[场景] 建筑结构程序材质已启用（{bound_groups} 类）；"
        f"家具/织物等 {preserved_original} 个部件保留原厂 MDL 表面"
    )


def neutralize_hospital_materials():
    material_path = "/World/Looks/NeutralHospital"
    sim_utils.spawn_preview_surface(
        material_path,
        sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55), roughness=0.8),
    )
    sim_utils.bind_visual_material(
        "/World/Hospital",
        material_path,
        stronger_than_descendants=True,
    )
    print("[场景] 医院材质统一为中性灰，保证 VLM RGB 可用")


def configure_hospital_scene(material_mode):
    if material_mode == "realistic":
        realistic_hospital_materials()
    elif material_mode == "neutral":
        neutralize_hospital_materials()
    else:
        print("[场景] 保留医院原始材质")


def capture_camera(camera):
    rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    if depth.ndim == 3:
        depth = depth[..., 0]
    positions, quats_opengl = camera._view.get_world_poses()
    position = positions[0].detach().cpu().numpy()
    quat_ros = convert_camera_frame_orientation_convention(
        quats_opengl[0:1], origin="opengl", target="ros"
    )[0].detach().cpu().numpy()
    intrinsic = camera.data.intrinsic_matrices[0].detach().cpu().numpy()
    return rgb, depth.astype(np.float32), position, quat_ros, intrinsic


def refresh_camera(camera, scene, sim):
    """走完整仿真步让 render product 出新帧，再强制刷新相机 buffer。"""
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(sim.get_physics_dt())
    for _ in range(10):
        sim.render()
    camera.update(0.0, force_recompute=True)


def save_scan(output_dir, index, angle_deg, rgb, depth, camera_position, camera_quat, intrinsic):
    from PIL import Image

    scan_dir = output_dir / "scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    stem = f"scan_{index:02d}"
    rgb_path = scan_dir / f"{stem}_rgb.png"
    depth_path = scan_dir / f"{stem}_depth.npy"
    meta_path = scan_dir / f"{stem}_camera.json"
    Image.fromarray(rgb).save(rgb_path)
    np.save(depth_path, depth)
    metadata = {
        "angle_deg": float(angle_deg),
        "rgb": str(rgb_path),
        "depth": str(depth_path),
        "camera_position": camera_position.tolist(),
        "camera_quat_ros": camera_quat.tolist(),
        "intrinsic": intrinsic.tolist(),
    }
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    metadata["camera_meta"] = str(meta_path)
    return metadata


COLOR_KEYWORDS = {"红": "red", "蓝": "blue", "绿": "green", "黄": "yellow"}
BOX_COLORS = {
    "red": (1.0, 0.02, 0.01),
    "blue": (0.02, 0.15, 1.0),
    "green": (0.02, 0.8, 0.1),
    "yellow": (1.0, 0.8, 0.02),
}


def detect_color(text):
    for keyword, color_name in COLOR_KEYWORDS.items():
        if keyword in str(text):
            return color_name
    return None


def parse_decoys(values, target_color):
    decoys = []
    for index, value in enumerate(values):
        if len(value) != 3:
            raise ValueError(f"第 {index + 1} 个 --decoy 需要 X Y COLOR 三个参数")
        try:
            x = float(value[0])
            y = float(value[1])
        except ValueError as error:
            raise ValueError(f"第 {index + 1} 个 --decoy 的 X/Y 必须是数字: {value}") from error
        color_name = str(value[2]).lower()
        if color_name not in BOX_COLORS:
            choices = ", ".join(BOX_COLORS)
            raise ValueError(f"干扰物颜色必须是 {choices}，收到 {color_name}")
        if color_name == target_color:
            raise ValueError("干扰物不能与目标同色；当前颜色 mask 无法区分多个同色箱子")
        decoys.append((x, y, color_name))
    return decoys


def color_pixel_mask(rgb, color_name):
    values = rgb.astype(np.float32)
    red = values[..., 0]
    green = values[..., 1]
    blue = values[..., 2]
    if color_name == "red":
        mask = (red > 80) & (red > 1.35 * green) & (red > 1.35 * blue)
    elif color_name == "blue":
        mask = (blue > 80) & (blue > 1.35 * red) & (blue > 1.35 * green)
    elif color_name == "green":
        mask = (green > 60) & (green > 1.3 * red) & (green > 1.3 * blue)
    elif color_name == "yellow":
        mask = (red > 100) & (green > 80) & (blue < 0.7 * np.minimum(red, green))
    else:
        return None
    return mask


def color_mask_stats(rgb, color_name):
    mask = color_pixel_mask(rgb, color_name)
    if mask is None:
        return None
    rows, cols = np.nonzero(mask)
    if rows.size < 30:
        return None
    x1, x2 = np.percentile(cols, [2, 98])
    y1, y2 = np.percentile(rows, [2, 98])
    bbox = [
        float(x1 / rgb.shape[1]),
        float(y1 / rgb.shape[0]),
        float(x2 / rgb.shape[1]),
        float(y2 / rgb.shape[0]),
    ]
    return bbox, int(rows.size)


def color_mask_bbox(rgb, color_name):
    stats = color_mask_stats(rgb, color_name)
    return stats[0] if stats is not None else None


def bbox_iou(first, second):
    if first is None or second is None:
        return 0.0
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_first = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_second = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area_first + area_second - intersection
    return float(intersection / union) if union > 0 else 0.0


def run_vlm_query(scan_records, output_dir):
    result_path = output_dir / "vlm_results.json"
    command = [
        str(args_cli.vlm_python),
        str(VLM_SCRIPT),
        "--instruction",
        args_cli.instruction,
        "--config",
        str(VLM_CONFIG),
        "--output",
        str(result_path),
    ]
    for record in scan_records:
        command.extend(["--image", record["rgb"]])
    environment = vlm_subprocess_environment()
    print(f"[VLM] 子进程查询 {len(scan_records)} 张扫描图")
    subprocess.run(command, check=True, env=environment)
    with open(result_path, encoding="utf-8") as file:
        return json.load(file), result_path


def vlm_subprocess_environment():
    conda_prefix = str(args_cli.vlm_python.parents[1])
    home = os.environ.get("HOME", "/home/k")
    return {
        "HOME": home,
        "USER": os.environ.get("USER", "k"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PATH": f"{args_cli.vlm_python.parent}:/usr/local/bin:/usr/bin:/bin",
        "CONDA_PREFIX": conda_prefix,
        "CONDA_DEFAULT_ENV": "vlm_env",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": os.path.join(home, ".cache", "huggingface"),
        "PYTHONNOUSERSITE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }


class PersistentVLMClient:
    """常驻 VLM 子进程，避免每个扫描角度重复加载模型。"""

    def __init__(self):
        self._process = None
        self._queue = queue.Queue()
        self._ready = threading.Event()
        self._request_id = 0

    def start(self):
        if self._process is not None:
            return
        command = [
            str(args_cli.vlm_python),
            str(VLM_SCRIPT),
            "--instruction",
            args_cli.instruction,
            "--config",
            str(VLM_CONFIG),
            "--interactive",
        ]
        self._process = subprocess.Popen(
            command,
            env=vlm_subprocess_environment(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_output, daemon=True).start()
        if not self._ready.wait(timeout=180.0):
            raise RuntimeError("VLM 常驻进程启动超时")

    def _read_output(self):
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                print(f"[VLM] {raw}")
                continue
            if payload.get("event") == "ready":
                self._ready.set()
            else:
                self._queue.put(payload)
        self._ready.set()

    def query(self, image_path, instruction):
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("VLM 常驻进程未启动")
        self._request_id += 1
        request_id = self._request_id
        request = {
            "id": request_id,
            "image": str(image_path),
            "instruction": instruction,
        }
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self._process.stdin.flush()
        deadline = time.monotonic() + 180.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("VLM 查询超时")
            try:
                response = self._queue.get(timeout=remaining)
            except queue.Empty as error:
                raise RuntimeError("VLM 查询超时") from error
            if response.get("id") == request_id:
                return response["result"], float(response.get("elapsed_s", 0.0))

    def close(self):
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=3.0)
        self._process = None


def get_vlm_client():
    global VLM_CLIENT
    if VLM_CLIENT is None:
        VLM_CLIENT = PersistentVLMClient()
        VLM_CLIENT.start()
    return VLM_CLIENT


def close_vlm_client():
    global VLM_CLIENT
    if VLM_CLIENT is not None:
        VLM_CLIENT.close()
        VLM_CLIENT = None


def start_voice_service(config_path, destinations_path, source, audio_file=None):
    """启动 vlm_env 中的 ASR 子进程，并加载固定目的地注册表。"""
    config_path = Path(config_path).expanduser().resolve()
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)["voice"]
    python = Path(config["worker_python"]).expanduser()
    if not python.exists():
        raise FileNotFoundError(f"ASR Python 不存在: {python}")
    registry = DestinationRegistry.from_yaml(destinations_path)
    conda_prefix = str(python.parents[1])
    home = os.environ.get("HOME", "/home/k")
    environment = {
        "HOME": home,
        "USER": os.environ.get("USER", "k"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PATH": f"{python.parent}:/usr/local/bin:/usr/bin:/bin",
        "CONDA_PREFIX": conda_prefix,
        "CONDA_DEFAULT_ENV": "vlm_env",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HOME": os.path.join(home, ".cache", "huggingface"),
        "PYTHONNOUSERSITE": "1",
    }
    command = [
        str(python),
        str(VOICE_WORKER),
        "--config",
        str(config_path),
        "--source",
        source,
    ]
    if audio_file is not None:
        command.extend(["--audio-file", str(Path(audio_file).expanduser().resolve())])
    service = VoiceCommandService(command, env=environment)
    service.start()
    return service, registry


def start_tts_service(config_path):
    """启动 Piper TTS 常驻子进程；合成和播放都不占用导航主循环。"""
    config_path = Path(config_path).expanduser().resolve()
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)["voice"]
    tts_config = config["tts"]
    python = Path(
        tts_config.get("worker_python", config["worker_python"])
    ).expanduser()
    if not python.exists():
        raise FileNotFoundError(f"TTS Python 不存在: {python}")
    environment = os.environ.copy()
    environment.update(
        {
            "CONDA_PREFIX": str(python.parents[1]),
            "CONDA_DEFAULT_ENV": "vlm_env",
            "PYTHONNOUSERSITE": "1",
            "PATH": f"{python.parent}:/usr/local/bin:/usr/bin:/bin",
        }
    )
    command = [
        str(python),
        str(TTS_WORKER),
        "--config",
        str(config_path),
    ]
    service = TtsService(
        command,
        env=environment,
        max_pending=int(tts_config.get("max_pending", 4)),
        echo_cooldown_s=float(tts_config.get("echo_cooldown_s", 2.0)),
        echo_memory_s=float(tts_config.get("echo_memory_s", 15.0)),
        echo_similarity=float(tts_config.get("echo_similarity", 0.72)),
        echo_min_chars=int(tts_config.get("echo_min_chars", 6)),
    )
    service.start()
    if not service.ready.wait(timeout=20.0):
        service.close()
        raise RuntimeError("TTS worker 启动超时")
    return service


def wait_for_initial_voice_destination(service, registry, sim, tts_service=None):
    """语音模式下阻塞等待第一个有效目的地；无效命令会提示并继续等待。"""
    print(f"[语音] 等待目的地，可用地点: {registry.label_summary()}")
    while sim_app.is_running():
        for transcript in service.poll():
            print(
                f"[语音] 识别={transcript.text!r}, source={transcript.source}, "
                f"耗时={transcript.elapsed_s if transcript.elapsed_s is not None else 0.0:.2f}s"
            )
            if is_stop_command(transcript.text):
                return None, None, transcript
            if (
                tts_service is not None
                and tts_service.should_ignore_transcript(transcript.text)
            ):
                print("[语音/TTS] 播报期间忽略麦克风回声")
                continue
            try:
                destination, instance = registry.resolve_with_instance(transcript.text)
                return destination, instance, transcript
            except DestinationNotFoundError as error:
                print(f"[语音] {error}")
        if not args_cli.headless:
            sim.render()
        time.sleep(0.05)
    return None, None, None


def select_target(scan_records, vlm_results, instruction="", target_color=None):
    from PIL import Image

    candidates = []
    for record, result in zip(scan_records, vlm_results):
        target_object = result.get("target_object")
        rgb = np.asarray(Image.open(record["rgb"]).convert("RGB"))
        depth = np.load(record["depth"])
        vlm_bbox = result.get("target_bbox")
        target_text = f"{target_object or ''} {instruction}"
        color_name = target_color or detect_color(target_text)
        vlm_target_valid = bool(target_object) and str(target_object).strip().lower() not in {
            "null",
            "none",
            "",
        }
        if color_name is not None:
            color_stats = color_mask_stats(rgb, color_name)
            if color_stats is None:
                print(
                    f"[定位] {Path(record['rgb']).name}: 跳过 {color_name} 目标不可见 "
                    f"(VLM bbox={vlm_bbox})"
                )
                continue
            bbox, color_mask_area = color_stats
            color_mask = color_pixel_mask(rgb, color_name)
            bbox_source = "color_mask" if vlm_target_valid else "color_only_fallback"
            if not vlm_target_valid:
                target_object = f"{color_name} 目标(颜色回退)"
                print(
                    f"[定位] {Path(record['rgb']).name}: VLM 未识别目标，"
                    f"使用 {color_name} 像素回退"
                )
        else:
            if not vlm_target_valid:
                continue
            bbox = vlm_bbox
            if not bbox_is_reliable(bbox, rgb.shape[1], rgb.shape[0]):
                print(
                    f"[定位] {Path(record['rgb']).name}: 跳过 VLM 贴边/异常 bbox {bbox}"
                )
                continue
            color_mask_area = 0
            color_mask = None
            bbox_source = "vlm"
        if bbox is None:
            print(f"[定位] {Path(record['rgb']).name}: 跳过 VLM 未返回 bbox")
            continue

        localization = locate_target_from_bbox(
            depth,
            bbox,
            record["intrinsic"],
            pixel_mask=color_mask,
        )
        if not localization["valid"]:
            print(f"[定位] {Path(record['rgb']).name}: 跳过 {localization['reason']}")
            continue
        world = camera_to_world(
            localization["camera_3d"], record["camera_position"], record["camera_quat_ros"]
        )
        image_height, image_width = rgb.shape[:2]
        vlm_bbox_iou = 0.0
        if color_name is not None and vlm_bbox is not None:
            vlm_pixels = normalize_bbox(vlm_bbox, image_width, image_height)
            color_pixels = normalize_bbox(bbox, image_width, image_height)
            vlm_bbox_iou = bbox_iou(vlm_pixels, color_pixels)
        bbox_pixels = localization["bbox_pixels"]
        bbox_area = max(
            1,
            (bbox_pixels[2] - bbox_pixels[0]) * (bbox_pixels[3] - bbox_pixels[1]),
        )
        depth_coverage = localization["valid_pixels"] / bbox_area
        if color_name is not None:
            score = (
                2.0
                + 2.0 * vlm_bbox_iou
                + 10.0 * color_mask_area / (image_width * image_height)
                + 0.5 * depth_coverage
            )
        else:
            score = bbox_area / (image_width * image_height) + 0.5 * depth_coverage
        candidate = {
            "record": record,
            "result": {
                **result,
                "target_object": target_object,
                "target_bbox": bbox,
                "bbox_source": bbox_source,
            },
            "vlm_raw_bbox": vlm_bbox,
            "bbox_source": bbox_source,
            "bbox": bbox,
            "localization": localization,
            "world": world,
            "score": float(score),
            "vlm_bbox_iou": float(vlm_bbox_iou),
            "color_mask_area": int(color_mask_area),
            "depth_coverage": float(depth_coverage),
        }
        candidates.append(candidate)
        print(
            f"[定位] {Path(record['rgb']).name}: target={target_object}, "
            f"bbox_source={bbox_source}, depth={localization['depth']:.2f}m, "
            f"world=({world[0]:.2f},{world[1]:.2f},{world[2]:.2f}), "
            f"score={score:.2f}, vlm_iou={vlm_bbox_iou:.2f}"
        )

    if not candidates:
        return None
    selected = max(candidates, key=lambda item: item["score"])
    print(
        f"[选择] {Path(selected['record']['rgb']).name}: "
        f"score={selected['score']:.2f}, source={selected['bbox_source']}"
    )
    return selected


def save_visualization(grid, meta, global_path, actual_path, start, target, goal, success, output_path):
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
    axis.plot(target[0], target[1], "rs", markersize=9, label="VLM target")
    axis.plot(*goal, "r*", markersize=12, label="Standoff goal")
    axis.set_title(f"End-to-end VLM navigation ({'success' if success else 'failed'})")
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def turn_robot_to_yaw(controller, robot, scene, sim, target_yaw):
    """用机器人策略原地转向目标 yaw，停稳后返回。"""
    profile = ACTIVE_ROBOT_PROFILE
    if profile is None or profile.scan_turn_mode != "policy":
        raise RuntimeError("当前机器人 profile 未启用策略转身扫描")
    policy_substeps = int(round(profile.policy_dt / sim.get_physics_dt()))
    max_steps = max(1, int(profile.scan_turn_max_seconds / profile.policy_dt))
    start_x, start_y, _, start_yaw, _ = get_pose(robot)
    for step_index in range(max_steps):
        _, _, _, current_yaw, _ = get_pose(robot)
        error = wrap_angle(target_yaw - current_yaw)
        if abs(error) <= profile.scan_turn_tolerance_rad:
            break
        angular_vel = math.copysign(
            min(profile.scan_turn_angular_vel, max(0.15, abs(error) * 2.0)),
            error,
        )
        controller.send_command(0.0, angular_vel, lateral_vel=0.0)
        policy_step(controller, robot, scene, sim, policy_substeps)
        # GUI 下转身过程也要刷新视口，否则画面会停在旧视角直到拍照点才跳帧。
        if not args_cli.headless and step_index % 5 == 0:
            update_follow_camera(robot, sim)
            sim.render()
    controller.stop()
    for _ in range(profile.scan_settle_policy_steps):
        policy_step(controller, robot, scene, sim, policy_substeps)
    end_x, end_y, _, end_yaw, _ = get_pose(robot)
    print(
        f"[扫描/转身] yaw {math.degrees(start_yaw):.1f}° -> "
        f"{math.degrees(end_yaw):.1f}° (target {math.degrees(target_yaw):.1f}°), "
        f"drift={math.hypot(end_x - start_x, end_y - start_y):.3f}m"
    )


def localize_target_with_vlm(
    robot,
    scene,
    sim,
    camera,
    controller,
    stand_target,
    stand_height,
    start,
    target_color,
    scan_xy=None,
    base_yaw=0.0,
    reset_pose=True,
    query_dir=None,
    reuse_vlm_result=True,
    expected_target_xy=None,
    max_expected_error_m=VLM_REGISTERED_TARGET_MAX_ERROR_M,
):
    """执行四视角扫描、VLM 查询和目标定位。"""
    scan_xy = tuple(scan_xy) if scan_xy is not None else tuple(start)
    query_dir = Path(query_dir) if query_dir is not None else args_cli.output_dir
    hold_substeps = (
        int(round(ACTIVE_ROBOT_PROFILE.policy_dt / sim.get_physics_dt()))
        if ACTIVE_ROBOT_PROFILE is not None
        else 4
    )
    scan_records = []
    vlm_results = []
    selected = None
    vlm_result_path = None
    use_cached_vlm = reuse_vlm_result and args_cli.vlm_result is not None
    client = None if args_cli.inspect_only or use_cached_vlm else get_vlm_client()
    use_policy_turn = (
        ACTIVE_ROBOT_PROFILE is not None
        and ACTIVE_ROBOT_PROFILE.scan_turn_mode == "policy"
    )
    if use_policy_turn:
        if reset_pose:
            set_root_pose(robot, scan_xy[0], scan_xy[1], stand_height, base_yaw)
            robot.write_joint_state_to_sim(stand_target, robot.data.default_joint_vel)
            robot.set_joint_position_target(stand_target)
            controller.reset()
        controller.stop()
        for _ in range(20):
            policy_step(controller, robot, scene, sim, hold_substeps)

    for index, angle_deg in enumerate(normalize_scan_order(args_cli.scan_angles_deg)):
        if use_policy_turn:
            turn_robot_to_yaw(
                controller,
                robot,
                scene,
                sim,
                base_yaw + math.radians(angle_deg),
            )
        else:
            yaw = base_yaw + math.radians(angle_deg)
            set_root_pose(robot, scan_xy[0], scan_xy[1], stand_height, yaw)
            robot.write_joint_state_to_sim(stand_target, robot.data.default_joint_vel)
            robot.set_joint_position_target(stand_target)
            hold_default_stance(robot, scene, sim, 30, substeps=hold_substeps)
            update_follow_camera(robot, sim)
            refresh_camera(camera, scene, sim)
            capture_camera(camera)
            hold_default_stance(robot, scene, sim, 10, substeps=hold_substeps)
        update_follow_camera(robot, sim)
        refresh_camera(camera, scene, sim)
        rgb, depth, camera_position, camera_quat, intrinsic = capture_camera(camera)
        record = save_scan(
            query_dir,
            index,
            angle_deg,
            rgb,
            depth,
            camera_position,
            camera_quat,
            intrinsic,
        )
        scan_records.append(record)
        print(
            f"[扫描] yaw={angle_deg:.0f}deg, "
            f"camera=({camera_position[0]:.2f},{camera_position[1]:.2f},"
            f"{camera_position[2]:.2f}) -> {record['rgb']}"
        )
        if client is not None:
            result, elapsed = client.query(record["rgb"], args_cli.instruction)
            result["image"] = str(record["rgb"])
            result["elapsed_s"] = elapsed
            vlm_results.append(result)
            print(
                f"[VLM/顺序] yaw={angle_deg:.0f}deg: "
                f"target={result.get('target_object')}, bbox={result.get('target_bbox')}, "
                f"耗时={elapsed:.1f}s"
            )
            candidate = select_target(
                [record],
                [result],
                args_cli.instruction,
                target_color,
            )
            if candidate is not None:
                if expected_target_xy is not None:
                    candidate_error = math.hypot(
                        candidate["world"][0] - expected_target_xy[0],
                        candidate["world"][1] - expected_target_xy[1],
                    )
                    if not is_registered_target_match(
                        candidate["world"],
                        expected_target_xy,
                        max_error_m=max_expected_error_m,
                    ):
                        print(
                            f"[定位校验] {Path(record['rgb']).name}: "
                            f"候选距注册目标 {candidate_error:.2f}m "
                            f"> {max_expected_error_m:.1f}m，拒绝并继续扫描"
                        )
                        candidate = None
                if candidate is not None:
                    selected = candidate
                    break
        gui_wait(sim, args_cli.gui_angle_wait, f"扫描视角 {angle_deg:.0f}°")

    if args_cli.inspect_only:
        print("[检查] 扫描图已保存，未调用 VLM。")
        hold_gui_window(sim)
        close_and_exit(0)

    query_start = time.time()
    if selected is not None:
        vlm_result_path = query_dir / "vlm_results.json"
        vlm_result_path.write_text(
            json.dumps(
                {"instruction": args_cli.instruction, "results": vlm_results},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[VLM] 提前定位成功，结果={vlm_result_path}")
    elif use_cached_vlm:
        with open(args_cli.vlm_result, encoding="utf-8") as file:
            vlm_payload = json.load(file)
        vlm_result_path = args_cli.vlm_result
        selected = select_target(
            scan_records,
            vlm_payload["results"],
            args_cli.instruction,
            target_color,
        )
    if selected is None:
        if expected_target_xy is not None:
            raise RuntimeError(
                "VLM 未找到与注册位置匹配的目标；"
                f"候选必须在 {max_expected_error_m:.1f} m 内"
            )
        raise RuntimeError("VLM 未在所有扫描视图中定位到目标")

    if client is not None and not args_cli.voice_vlm:
        close_vlm_client()

    target_world = selected["world"]
    localization_error = math.hypot(
        target_world[0] - args_cli.target[0],
        target_world[1] - args_cli.target[1],
    )
    print(f"[定位误差] {localization_error:.3f}m")
    return {
        "scan_records": scan_records,
        "vlm_result_path": vlm_result_path,
        "selected": selected,
        "target_world": target_world,
        "localization_error": localization_error,
    }


def close_and_exit(code):
    sys.stdout.flush()
    sys.stderr.flush()
    closer = threading.Thread(target=sim_app.close, daemon=True)
    closer.start()
    closer.join(timeout=10.0)
    os._exit(code)


def main():
    global ACTIVE_ROBOT_PROFILE
    ACTIVE_ROBOT_PROFILE = get_robot_profile(args_cli.robot_config, args_cli.robot)
    if args_cli.policy is None:
        args_cli.policy = PROJECT_ROOT / ACTIVE_ROBOT_PROFILE.policy
    if args_cli.max_linear_vel is None:
        args_cli.max_linear_vel = ACTIVE_ROBOT_PROFILE.default_max_linear_vel
    if args_cli.settle_steps is None:
        args_cli.settle_steps = ACTIVE_ROBOT_PROFILE.settle_steps
    if args_cli.camera_distance is None:
        args_cli.camera_distance = ACTIVE_ROBOT_PROFILE.follow_camera_distance
    if args_cli.camera_height is None:
        args_cli.camera_height = ACTIVE_ROBOT_PROFILE.follow_camera_height
    if args_cli.camera_side is None:
        args_cli.camera_side = ACTIVE_ROBOT_PROFILE.follow_camera_side
    if args_cli.camera_lookahead is None:
        args_cli.camera_lookahead = ACTIVE_ROBOT_PROFILE.follow_camera_lookahead
    if args_cli.camera_look_height is None:
        args_cli.camera_look_height = ACTIVE_ROBOT_PROFILE.follow_camera_look_height
    if not args_cli.policy.exists():
        raise FileNotFoundError(f"策略不存在: {args_cli.policy}")
    args_cli.output_dir.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, encoding="utf-8") as file:
        config = yaml.safe_load(file)["navigation"]
    global_config = config["global"]
    local_config = config["local"]

    grid = np.load(args_cli.map)
    with open(args_cli.metadata, encoding="utf-8") as file:
        meta = json.load(file)
    resolution = float(config["map"]["resolution"])
    origin = (float(meta["min_x"]), float(meta["min_y"]))
    planner = AStarPlanner(
        grid_resolution=resolution,
        heuristic_weight=float(global_config["heuristic_weight"]),
        min_distance_to_goal=float(global_config["min_distance_to_goal"]),
        origin=origin,
    )

    mission_spec = None
    if args_cli.mission is not None:
        mission_spec = load_mission(args_cli.mission)
        mission_scene = mission_spec.scene
        args_cli.start = list(mission_scene.start)
        args_cli.instruction = mission_scene.instruction
        args_cli.target = list(mission_scene.target)
        args_cli.target_color = mission_scene.target_color
        args_cli.decoy = [
            [x, y, color] for x, y, color in mission_scene.decoys
        ]
        print(
            f"[任务] {mission_spec.name}: "
            + " -> ".join(goal.label for goal in mission_spec.goals)
        )

    start = tuple(float(value) for value in args_cli.start)
    target_truth = tuple(float(value) for value in args_cli.target)
    instruction_color = detect_color(args_cli.instruction)
    target_color = args_cli.target_color or instruction_color or "red"
    if (
        args_cli.target_color is not None
        and instruction_color is not None
        and args_cli.target_color != instruction_color
    ):
        print("[错误] 指令颜色与 --target-color 冲突，拒绝启动。")
        print(f"       指令颜色={instruction_color}, 实际生成目标箱颜色={args_cli.target_color}")
        print("       --target-color 决定场景中目标箱子的真实颜色，不是可选覆盖。")
        print(
            f"       若要寻找{instruction_color}箱子，请把 --target-color 改为 "
            f"{instruction_color}，并确保 --decoy 中没有同色箱子。"
        )
        close_and_exit(2)
    decoys = parse_decoys(args_cli.decoy, target_color)
    safety_dilation = (
        args_cli.safety_dilation
        if args_cli.safety_dilation is not None
        else ACTIVE_ROBOT_PROFILE.safety_dilation_cells
    )
    semantic_registry = (
        DestinationRegistry.from_yaml(args_cli.voice_destinations)
        if args_cli.semantic or args_cli.voice_vlm
        else None
    )

    print("=" * 64)
    if args_cli.semantic or args_cli.voice_vlm:
        print(
            "阶段 7: 语音目的地 -> A*/DWA -> "
            f"{ACTIVE_ROBOT_PROFILE.display_name} policy"
        )
    else:
        print(
            "阶段 7: VLM -> 目标定位 -> A*/DWA -> "
            f"{ACTIVE_ROBOT_PROFILE.display_name} policy"
        )
    print("=" * 64)
    print(f"[机器人] {ACTIVE_ROBOT_PROFILE.display_name} ({args_cli.robot})")
    if not args_cli.semantic:
        print(f"[指令] {args_cli.instruction}")
        print(f"[场景真值] target={target_truth}, color={target_color}")
        if decoys:
            print(f"[干扰物] {decoys}")

    enhanced_render = not args_cli.no_enhanced_render
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=ACTIVE_ROBOT_PROFILE.physics_dt,
            device=args_cli.device,
            render=sim_utils.RenderCfg(
                enable_ambient_occlusion=enhanced_render,
                enable_reflections=enhanced_render,
                enable_global_illumination=False,
            ),
        )
    )
    sim.set_camera_view(
        eye=(start[0] - 2.4, start[1] + 0.8, 1.6),
        target=(start[0] + 0.6, start[1], 0.3),
    )
    base_robot_cfg = (
        UNITREE_GO2_CFG if ACTIVE_ROBOT_PROFILE.asset == "go2" else SPOT_CFG
    )
    robot_cfg = base_robot_cfg.replace(prim_path="{ENV_REGEX_NS}/Robot")
    camera_cfg = build_camera_cfg(ACTIVE_ROBOT_PROFILE)
    scene_cfg_type = build_scene_cfg(robot_cfg, camera_cfg)
    scene = InteractiveScene(scene_cfg_type(num_envs=1, env_spacing=5.0))
    sim.reset()
    configure_hospital_scene(args_cli.hospital_materials)
    if args_cli.semantic or args_cli.voice_vlm:
        for destination in semantic_registry.destinations:
            if destination.kind != "target":
                continue
            spawn_colored_box(
                destination.target,
                args_cli.target_size,
                destination.color,
                f"/World/Targets/voice_{destination.destination_id}",
            )
    elif not args_cli.no_target:
        spawn_colored_box(
            target_truth,
            args_cli.target_size,
            target_color,
            f"/World/Targets/target_{target_color}",
        )
        for index, (x, y, color_name) in enumerate(decoys):
            spawn_colored_box(
                (x, y, target_truth[2]),
                args_cli.target_size,
                color_name,
                f"/World/Targets/decoy_{index}_{color_name}",
            )

    robot = scene["robot"]
    camera = scene["camera"]
    scene.update(sim.get_physics_dt())
    stand_target = display_stance_target(robot)
    robot.write_joint_state_to_sim(stand_target, robot.data.default_joint_vel)
    robot.set_joint_position_target(stand_target)
    set_root_pose(
        robot,
        start[0],
        start[1],
        ACTIVE_ROBOT_PROFILE.initial_height,
        math.radians(args_cli.start_yaw_deg),
    )
    scene.write_data_to_sim()
    for _ in range(args_cli.settle_steps):
        robot.set_joint_position_target(stand_target)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(sim.get_physics_dt())
    stand_height = get_pose(robot)[2]

    initial_policy_substeps = int(
        round(ACTIVE_ROBOT_PROFILE.policy_dt / ACTIVE_ROBOT_PROFILE.physics_dt)
    )
    controller = LocomotionController(
        args_cli.policy,
        action_scale=ACTIVE_ROBOT_PROFILE.action_scale,
        policy_dt=ACTIVE_ROBOT_PROFILE.policy_dt,
        device=str(robot.device),
        max_linear_accel=args_cli.command_accel,
        max_lateral_accel=args_cli.lateral_accel,
        max_angular_accel=args_cli.yaw_accel,
        policy_joint_names=(
            GO2_POLICY_JOINT_NAMES if args_cli.policy_joint_order == "source" else None
        ),
    )
    controller.attach(robot)
    controller.stop()
    for _ in range(args_cli.policy_warmup_steps):
        policy_step(controller, robot, scene, sim, initial_policy_substeps)
    warm_height = get_pose(robot)[2]
    print(f"[站立] 展示站姿={stand_height:.3f}m, 策略零速站姿={warm_height:.3f}m")
    keyboard_state = {"requested": False}
    keyboard = None
    if args_cli.control_mode != "auto":
        keyboard = create_keyboard(robot.device, keyboard_state)
    if not args_cli.headless:
        recover_default_stance(
            robot,
            scene,
            sim,
            args_cli.stand_steps,
        )
        if args_cli.camera_mode == "follow-bound":
            try:
                setup_follow_camera(robot, sim)
            except Exception as error:
                print(f"[相机] 绑定跟随相机失败，回退动态跟随: {error}")
                args_cli.camera_mode = "follow-dynamic"
        update_follow_camera(robot, sim)
        print(f"[GUI] 机器狗起点=({start[0]:.2f},{start[1]:.2f})，相机已切换为跟随视角")
        initial_wait = 1.0 if args_cli.control_mode == "keyboard" else args_cli.gui_initial_wait
        gui_wait(sim, initial_wait, "等待观察站立姿态")
        save_viewport_snapshot(
            sim,
            args_cli.output_dir / "gui_follow_standing.png",
            "站立跟随视角",
        )

    if args_cli.control_mode == "keyboard" and not args_cli.inspect_only:
        user_exit = run_keyboard_teleop(
            controller,
            keyboard,
            keyboard_state,
            robot,
            scene,
            sim,
            float(local_config["dt"]),
        )
        if not user_exit:
            hold_gui_window(sim)
        close_and_exit(0)

    voice_service = None
    tts_service = None
    voice_registry = None
    voice_override_active = False
    voice_arrived = False
    voice_waiting = False
    voice_stop_requested = False
    voice_completed_destinations = []
    voice_goal_xy = None
    voice_last_destination = None
    voice_last_label = None
    voice_events = []
    mission_voice_override = False
    voice_initial_destination = None
    voice_initial_instance = None
    voice_initial_label = None
    voice_initial_transcript = None

    def speak_reply(text):
        if tts_service is not None:
            tts_service.say(text)

    if args_cli.voice_enable:
        if args_cli.voice_reply:
            try:
                tts_service = start_tts_service(args_cli.voice_config)
            except Exception as error:
                print(f"[语音/TTS失败] 无法启动 TTS worker: {error}")
                close_and_exit(1)

        try:
            voice_service, voice_registry = start_voice_service(
                args_cli.voice_config,
                args_cli.voice_destinations,
                args_cli.voice_source,
                args_cli.voice_audio,
            )
            print(f"[语音] 已启动 source={args_cli.voice_source}")
        except Exception as error:
            print(f"[语音失败] 无法启动 ASR worker: {error}")
            close_and_exit(1)
        if args_cli.voice_vlm:
            preload_started = time.monotonic()
            try:
                print("[VLM] 启动时预加载 Qwen2.5-VL，ASR 同时保持监听...")
                get_vlm_client()
                print(
                    f"[VLM] 预加载完成，耗时={time.monotonic() - preload_started:.1f}s"
                )
            except Exception as error:
                close_vlm_client()
                print(f"[VLM失败] 模型预加载失败: {error}")
                close_and_exit(1)
        if args_cli.semantic or args_cli.voice_vlm:
            speak_reply("Niko，您好，我是您的专属AI导航犬，请告诉我您想去哪。")
            (
                voice_initial_destination,
                voice_initial_instance,
                voice_initial_transcript,
            ) = (
                wait_for_initial_voice_destination(
                    voice_service,
                    voice_registry,
                    sim,
                    tts_service,
                )
            )
            if voice_initial_destination is None:
                if (
                    voice_initial_transcript is not None
                    and is_stop_command(voice_initial_transcript.text)
                ):
                    print("[退出] 收到结束导航命令，退出语音会话")
                    if tts_service is not None:
                        tts_service.say("好的，结束导航。")
                        tts_service.wait_until_idle(timeout_s=5.0)
                        tts_service.close()
                    close_and_exit(0)
                print("[语音失败] 未收到初始目的地")
                close_and_exit(1)

    if args_cli.semantic:
        destination = voice_initial_destination
        instance, initial_voice_path = select_nearest_reachable_instance(
            destination,
            start,
            planner=planner,
            grid=grid,
            safety_dilation=safety_dilation,
            preferred_instance=voice_initial_instance,
        )
        destination_label = (
            instance.label
            if instance is not None and instance.label
            else destination.label
        )
        if initial_voice_path is None:
            print(f"[语音失败] {destination_label} 没有可达实例")
            speak_reply(f"没有找到去{destination_label}的可达路线。")
            close_and_exit(1)
        voice_initial_instance = instance
        voice_initial_label = destination_label
        voice_approach = (
            instance.approach
            if instance is not None
            else destination_waypoint(destination, start, instance)
        )
        target_world = (voice_approach[0], voice_approach[1], stand_height)
        target_truth = (
            instance.vlm_target
            if instance is not None and instance.vlm_target is not None
            else (voice_approach[0], voice_approach[1], 0.0)
        )
        synthetic_goal = MissionGoal(
            "voice_initial",
            "pose",
            destination_label,
            pose=voice_approach,
        )
        instance_label = instance.instance_id if instance is not None else "default"
        print(f"[语音实例] {destination_label}/{instance_label} -> {voice_approach}")
        localization_error = 0.0
        vlm_result_path = None
        scan_records = []
        selected = {
            "record": {"rgb": None, "angle_deg": None},
            "result": {"target_object": destination_label},
            "bbox": None,
            "vlm_raw_bbox": None,
            "bbox_source": "voice_registry",
            "score": 1.0,
            "vlm_bbox_iou": 0.0,
            "color_mask_area": 0,
            "depth_coverage": 0.0,
        }
        voice_scene = (
            mission_spec.scene
            if mission_spec is not None
            else MissionScene(
                start=start,
                instruction=args_cli.instruction,
                target_color=target_color,
                target=target_truth,
                decoys=tuple(decoys),
            )
        )
        mission_spec = MissionSpec(
            name="voice_navigation",
            description=f"语音目的地: {destination_label}",
            scene=voice_scene,
            goals=(synthetic_goal,),
        )
        print(
            f"[语音目标] {destination_label} -> world={target_world}"
            + (" (远距离固定地标，使用地图粗导航)" if args_cli.voice_vlm else "")
        )
        speak_reply(f"好的，正在前往{destination_label}。")
    else:
        if args_cli.voice_vlm:
            destination = voice_initial_destination
            if not destination.vlm_enabled:
                print(
                    f"[语音/VLM失败] 地标 {destination.label} 当前未启用 VLM 定位；"
                    "可改用 --voice-semantic"
                )
                close_and_exit(2)
            nearest = nearest_instance_to(
                destination,
                start,
                preferred_instance=voice_initial_instance,
            )
            voice_initial_instance = nearest
            voice_initial_label = (
                nearest.label
                if nearest is not None and nearest.label
                else destination.label
            )
            speak_reply(f"好的，正在前往{voice_initial_label}。")
            if destination.kind == "target":
                target_truth = tuple(destination.target)
                target_color = destination.color
            else:
                target_truth = (
                    nearest.vlm_target
                    if nearest is not None and nearest.vlm_target is not None
                    else (nearest.approach[0], nearest.approach[1], 0.0)
                    if nearest is not None
                    else (destination.pose[0], destination.pose[1], 0.0)
                )
                target_color = None
            args_cli.target = list(target_truth)
            args_cli.target_color = target_color
            args_cli.instruction = (
                destination.vlm_instruction or f"去{destination.label}旁边"
            )
            mission_spec = None
            print(
                f"[语音/VLM] 指令={args_cli.instruction!r}, "
                f"目标真值={target_truth}"
            )
        try:
            localization = localize_target_with_vlm(
                robot,
                scene,
                sim,
                camera,
                controller,
                stand_target,
                stand_height,
                start,
                target_color,
                expected_target_xy=(
                    voice_initial_instance.vlm_target[:2]
                    if (
                        voice_initial_instance is not None
                        and voice_initial_instance.vlm_target is not None
                    )
                    else None
                ),
                max_expected_error_m=args_cli.vlm_instance_tolerance,
            )
        except Exception as error:
            metrics = {
                "success": False,
                "failure_reason": str(error),
                "instruction": args_cli.instruction,
                "target_color": target_color,
            }
            with open(args_cli.output_dir / "end_to_end_metrics.json", "w", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2, ensure_ascii=False)
            print(f"[失败] {metrics['failure_reason']}")
            close_and_exit(1)
        scan_records = localization["scan_records"]
        vlm_result_path = localization["vlm_result_path"]
        selected = localization["selected"]
        target_world = localization["target_world"]
        localization_error = localization["localization_error"]

    mission_goal_index = 0
    mission_goal_attempts = (
        [0 for _ in mission_spec.goals] if mission_spec is not None else []
    )
    mission_events = []
    mission_skipped_goals = []

    def record_mission_event(goal_index, status, reason, control_step, x, y, attempt=None):
        if mission_spec is None:
            return
        goal_spec = mission_spec.goals[goal_index]
        mission_events.append(
            {
                "goal_index": goal_index,
                "id": goal_spec.goal_id,
                "label": goal_spec.label,
                "kind": goal_spec.kind,
                "status": status,
                "reason": reason,
                "control_step": control_step,
                "pose": [x, y],
                "attempt": (
                    mission_goal_attempts[goal_index] + 1
                    if attempt is None
                    else attempt
                ),
            }
        )

    def record_skipped_goals(skipped_goals, control_step, x, y):
        for skipped in skipped_goals:
            entry = {
                "goal_index": skipped.goal_index,
                "id": skipped.goal.goal_id,
                "label": skipped.goal.label,
                "reason": skipped.reason,
                "control_step": control_step,
            }
            mission_skipped_goals.append(entry)
            record_mission_event(
                skipped.goal_index,
                "skipped",
                skipped.reason,
                control_step,
                x,
                y,
                attempt=0,
            )
            print(f"[任务/跳段] {skipped.goal.label}: {skipped.reason}")

    goal = None
    global_path = None
    failure_reason = None
    if mission_spec is not None:
        initial_selection = select_reachable_mission_goal(
            planner,
            grid,
            start,
            mission_spec,
            target_world[:2],
            args_cli.standoff,
            safety_dilation,
            start_index=0,
        )
        record_skipped_goals(initial_selection.skipped_goals, 0, start[0], start[1])
        if (
            initial_selection.goal_index is not None
            and initial_selection.path is not None
        ):
            mission_goal_index = initial_selection.goal_index
            goal = initial_selection.waypoint
            global_path = initial_selection.path
        else:
            failure_reason = initial_selection.failure_reason or (
                f"任务目标 {initial_selection.goal.label} 无法从当前位置规划路径"
                if initial_selection.goal is not None
                else "任务目标无法从当前位置规划路径"
            )
    else:
        goal, global_path = plan_target_standoff_route(
            planner,
            grid,
            start,
            target_world[:2],
            args_cli.standoff,
            safety_dilation=safety_dilation,
        )
    if global_path is None:
        metrics = {
            "success": False,
            "failure_reason": (
                failure_reason
                if mission_spec is not None
                else "A* 无法从起点到达目标前的停靠点"
            ),
            "instruction": args_cli.instruction,
            "target_color": target_color,
            "target_world": list(target_world),
            "target_truth": list(target_truth),
            "localization_error_m": localization_error,
            "vlm_result": str(vlm_result_path),
            "mission_events": mission_events,
            "mission_skipped_goals": mission_skipped_goals,
        }
        with open(args_cli.output_dir / "end_to_end_metrics.json", "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2, ensure_ascii=False)
        print(f"[失败] {metrics['failure_reason']}")
        close_and_exit(1)

    if selected.get("bbox_source") != "voice_registry":
        print(f"[目标] VLM估计=({target_world[0]:.2f},{target_world[1]:.2f})")
    print(f"[A*] 停靠点=({goal[0]:.2f},{goal[1]:.2f}), 路径={path_length(global_path):.2f}m")
    if args_cli.semantic or args_cli.voice_vlm:
        voice_override_active = True
        voice_goal_xy = goal
        voice_last_destination = voice_initial_destination
        voice_last_label = voice_initial_label or voice_initial_destination.label
        voice_events.append(
            {
                "status": "accepted",
                "text": voice_initial_transcript.text,
                "destination_id": voice_initial_destination.destination_id,
                "label": voice_last_label,
                "previous_goal": None,
                "goal": list(goal),
                "path_length_m": path_length(global_path),
                "control_step": 0,
                "pose": list(start),
            }
        )
        mission_spec = None

    local_params = DWAParams(
        predict_time=float(local_config["predict_time"]),
        dt=float(local_config["dt"]),
        max_linear_vel=float(args_cli.max_linear_vel),
        max_reverse_goal_distance=float(
            local_config.get("max_reverse_goal_distance", 2.0)
        ),
        turn_in_place_angle=float(local_config.get("turn_in_place_angle", 0.6)),
        turn_linear_vel=float(local_config.get("turn_linear_vel", 0.2)),
        max_angular_vel=float(args_cli.max_angular_vel),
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

    set_root_pose(robot, start[0], start[1], stand_height, initial_heading(global_path, start))
    robot.write_joint_state_to_sim(stand_target, robot.data.default_joint_vel)
    robot.set_joint_position_target(stand_target)
    controller.reset()
    scene.write_data_to_sim()
    scene.update(sim.get_physics_dt())
    update_follow_camera(robot, sim)
    gui_wait(sim, 1.0, "导航开始")

    physics_dt = sim.get_physics_dt()
    policy_dt = 0.02
    policy_substeps = int(round(policy_dt / physics_dt))
    policy_steps_per_control = int(round(local_params.dt / policy_dt))
    actual_path = []
    command_history = []
    heights = []
    upright_values = []
    collision_steps = 0
    zero_streak = 0
    replan_attempts = 0
    last_replan_reason = None
    progress_monitor = NavigationProgressMonitor(
        stall_window_steps=args_cli.stall_window_steps,
        min_progress_m=args_cli.min_progress_m,
    )
    progress_monitor.reset(math.hypot(goal[0] - start[0], goal[1] - start[1]))
    mission_segments = []
    mission_segment_start_step = 0
    mission_segment_start_pose = (start[0], start[1])
    navigation_arrival_pose = None
    navigation_arrival_goal_distance = None
    success = False
    failure_reason = None
    arrival_tolerance_used = args_cli.goal_tolerance
    navigation_loop_started_at = time.monotonic()
    policy_loop_wall_s = 0.0
    gui_frame_wall_s = 0.0
    timing_profile = None
    if args_cli.profile_timings:
        timing_profile = {
            "controller_act_s": 0.0,
            "write_data_to_sim_s": 0.0,
            "sim_step_s": 0.0,
            "state_update_s": 0.0,
            "dwa_step_s": 0.0,
            "policy_calls": 0,
            "physics_steps": 0,
        }

    for control_step in range(args_cli.max_control_steps):
        step_started = time.monotonic()
        x, y, z, yaw, upright = get_pose(robot)
        actual_path.append((x, y))
        heights.append(z)
        upright_values.append(upright)
        manual_command = (0.0, 0.0, 0.0)
        manual_active = False
        if keyboard is not None:
            manual_command = read_keyboard_command(keyboard)
            manual_active = any(abs(value) > 1e-6 for value in manual_command)

        if voice_service is not None:
            for transcript in voice_service.poll():
                print(
                    f"[语音] 识别={transcript.text!r}, source={transcript.source}, "
                    f"耗时={transcript.elapsed_s if transcript.elapsed_s is not None else 0.0:.2f}s"
                )
                if is_stop_command(transcript.text):
                    print("[语音] 收到停止命令，结束语音导航")
                    speak_reply("好的，结束导航。")
                    voice_stop_requested = True
                    voice_events.append(
                        {
                            "status": "stopped",
                            "text": transcript.text,
                            "control_step": control_step,
                            "pose": [x, y],
                        }
                    )
                    break
                if (
                    tts_service is not None
                    and tts_service.should_ignore_transcript(transcript.text)
                ):
                    print("[语音/TTS] 播报期间忽略麦克风回声")
                    voice_events.append(
                        {
                            "status": "echo_ignored",
                            "text": transcript.text,
                            "control_step": control_step,
                            "pose": [x, y],
                        }
                    )
                    continue
                try:
                    destination, explicit_instance = (
                        voice_registry.resolve_with_instance(transcript.text)
                    )
                except DestinationNotFoundError as error:
                    print(f"[语音] {error}")
                    voice_events.append(
                        {
                            "status": "rejected",
                            "text": transcript.text,
                            "reason": str(error),
                            "control_step": control_step,
                            "pose": [x, y],
                        }
                    )
                    continue

                if args_cli.voice_vlm:
                    if not voice_waiting:
                        reason = "当前正在导航，到达后再给出下一个目的地"
                        print(f"[语音/VLM] {reason}")
                        speak_reply("请先等到达当前目的地。")
                        voice_events.append(
                            {
                                "status": "rejected",
                                "text": transcript.text,
                                "destination_id": destination.destination_id,
                                "reason": reason,
                                "control_step": control_step,
                                "pose": [x, y],
                            }
                        )
                        continue
                    if not destination.vlm_enabled:
                        reason = (
                            f"地标 {destination.label} 当前未启用 VLM 定位"
                        )
                        print(f"[语音/VLM] {reason}")
                        speak_reply(f"{destination.label}暂时不支持视觉定位。")
                        voice_events.append(
                            {
                                "status": "rejected",
                                "text": transcript.text,
                                "destination_id": destination.destination_id,
                                "reason": reason,
                                "control_step": control_step,
                                "pose": [x, y],
                            }
                        )
                        continue
                    nearest = explicit_instance or nearest_instance_to(
                        destination,
                        (x, y),
                    )
                    destination_label = (
                        nearest.label
                        if nearest is not None and nearest.label
                        else destination.label
                    )
                    if destination.kind == "target":
                        target_truth = tuple(destination.target)
                        target_color = destination.color
                        route_standoff = destination.standoff
                    else:
                        target_truth = (
                            nearest.vlm_target
                            if nearest is not None and nearest.vlm_target is not None
                            else (nearest.approach[0], nearest.approach[1], 0.0)
                            if nearest is not None
                            else (destination.pose[0], destination.pose[1], 0.0)
                        )
                        target_color = None
                        route_standoff = args_cli.standoff
                    args_cli.target = list(target_truth)
                    args_cli.target_color = target_color
                    args_cli.instruction = (
                        destination.vlm_instruction or f"去{destination_label}旁边"
                    )
                    query_dir = args_cli.output_dir / f"voice_vlm_scan_{control_step:04d}"
                    try:
                        localization = localize_target_with_vlm(
                            robot,
                            scene,
                            sim,
                            camera,
                            controller,
                            stand_target,
                            stand_height,
                            (x, y),
                            target_color,
                            scan_xy=(x, y),
                            base_yaw=yaw,
                            reset_pose=False,
                            query_dir=query_dir,
                            reuse_vlm_result=False,
                            expected_target_xy=(
                                nearest.vlm_target[:2]
                                if (
                                    nearest is not None
                                    and nearest.vlm_target is not None
                                )
                                else None
                            ),
                            max_expected_error_m=args_cli.vlm_instance_tolerance,
                        )
                    except Exception as error:
                        reason = f"VLM 重定位失败: {error}"
                        print(f"[语音/VLM] {reason}")
                        speak_reply(
                            f"没有找到{destination_label}，请面向目标再说一次。"
                        )
                        voice_events.append(
                            {
                                "status": "rejected",
                                "text": transcript.text,
                                "destination_id": destination.destination_id,
                                "reason": reason,
                                "control_step": control_step,
                                "pose": [x, y],
                            }
                        )
                        continue

                    target_world = localization["target_world"]
                    localization_error = localization["localization_error"]
                    selected = localization["selected"]
                    vlm_result_path = localization["vlm_result_path"]
                    scan_records = localization["scan_records"]
                    voice_waypoint, voice_path = plan_target_standoff_route(
                        planner,
                        grid,
                        (x, y),
                        target_world[:2],
                        route_standoff,
                        safety_dilation=safety_dilation,
                    )
                    if not voice_path:
                        reason = f"VLM 目标 {destination_label} 当前不可达"
                        print(f"[语音/VLM] {reason}")
                        speak_reply(f"没有找到去{destination_label}的可达路线。")
                        voice_events.append(
                            {
                                "status": "rejected",
                                "text": transcript.text,
                                "destination_id": destination.destination_id,
                                "reason": reason,
                                "control_step": control_step,
                                "pose": [x, y],
                            }
                        )
                        continue

                    previous_goal = list(goal)
                    goal = voice_waypoint
                    global_path = voice_path
                    voice_override_active = True
                    voice_arrived = False
                    voice_waiting = False
                    voice_goal_xy = voice_waypoint
                    voice_last_destination = destination
                    voice_last_label = destination_label
                    replan_attempts = 0
                    last_replan_reason = None
                    zero_streak = 0
                    progress_monitor.reset(
                        math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                    )
                    voice_events.append(
                        {
                            "status": "accepted",
                            "text": transcript.text,
                            "destination_id": destination.destination_id,
                            "label": destination_label,
                            "mode": "vlm",
                            "vlm_target_world": list(target_world),
                            "vlm_bbox_source": selected["bbox_source"],
                            "previous_goal": previous_goal,
                            "goal": list(voice_waypoint),
                            "path_length_m": path_length(voice_path),
                            "control_step": control_step,
                            "pose": [x, y],
                        }
                    )
                    print(
                        f"[语音/VLM] VLM目标=({target_world[0]:.2f},{target_world[1]:.2f}) "
                        f"-> 停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                        f"路径={path_length(global_path):.2f}m"
                    )
                    speak_reply(f"好的，正在前往{destination_label}。")
                    continue

                voice_instance, voice_path = select_nearest_reachable_instance(
                    destination,
                    (x, y),
                    planner=planner,
                    grid=grid,
                    safety_dilation=safety_dilation,
                    preferred_instance=explicit_instance,
                )
                destination_label = (
                    voice_instance.label
                    if voice_instance is not None and voice_instance.label
                    else destination.label
                )
                if not voice_path:
                    reason = f"目的地 {destination_label} 当前不可达"
                    print(f"[语音] {reason}")
                    speak_reply(f"没有找到去{destination_label}的可达路线。")
                    voice_events.append(
                        {
                            "status": "rejected",
                            "text": transcript.text,
                            "destination_id": destination.destination_id,
                            "reason": reason,
                            "control_step": control_step,
                            "pose": [x, y],
                        }
                    )
                    continue
                voice_waypoint = (
                    voice_instance.approach
                    if voice_instance is not None
                    else destination_waypoint(destination, (x, y), explicit_instance)
                )

                previous_goal = list(goal)
                goal = voice_waypoint
                global_path = voice_path
                voice_override_active = True
                voice_arrived = False
                voice_waiting = False
                voice_goal_xy = voice_waypoint
                voice_last_destination = destination
                voice_last_label = destination_label
                replan_attempts = 0
                last_replan_reason = None
                zero_streak = 0
                progress_monitor.reset(
                    math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                )
                if mission_spec is not None and not mission_voice_override:
                    mission_voice_override = True
                    record_mission_event(
                        mission_goal_index,
                        "voice_override",
                        f"语音切换目的地: {destination_label}",
                        control_step,
                        x,
                        y,
                    )
                voice_events.append(
                    {
                        "status": "accepted",
                        "text": transcript.text,
                        "destination_id": destination.destination_id,
                        "label": destination_label,
                        "instance_id": (
                            voice_instance.instance_id
                            if voice_instance is not None
                            else None
                        ),
                        "previous_goal": previous_goal,
                        "goal": list(voice_waypoint),
                        "path_length_m": path_length(voice_path),
                        "control_step": control_step,
                        "pose": [x, y],
                    }
                )
                print(
                    f"[语音] 切换目的地 -> {destination_label} "
                    f"停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                    f"路径={path_length(global_path):.2f}m"
                )
                speak_reply(f"好的，正在前往{destination_label}。")

        if voice_stop_requested:
            print("[退出] 收到结束导航命令，停止机器人并准备保存结果")
            controller.stop()
            for _ in range(args_cli.stop_policy_steps):
                policy_step(controller, robot, scene, sim, policy_substeps)
            success = True
            break

        if voice_waiting:
            controller.send_command(0.0, 0.0, lateral_vel=0.0)
            for _ in range(policy_steps_per_control):
                policy_step(
                    controller,
                    robot,
                    scene,
                    sim,
                    policy_substeps,
                    timings=timing_profile,
                    state_update=args_cli.nav_state_update,
                )
            if not args_cli.headless:
                update_follow_camera(robot, sim)
                sim.render()
            if control_step % 10 == 0:
                print(
                    f"[语音/等待] step={control_step:03d} pose=({x:5.2f},{y:5.2f}) "
                    "等待下一个目的地"
                )
            pace_control_step(step_started, local_params.dt)
            continue

        goal_distance = math.hypot(goal[0] - x, goal[1] - y)
        arrival_tolerance = (
            args_cli.voice_arrival_tolerance
            if args_cli.semantic or args_cli.voice_vlm or voice_override_active
            else args_cli.goal_tolerance
        )
        arrival_tolerance_used = arrival_tolerance
        if not manual_active and goal_distance <= arrival_tolerance:
            navigation_arrival_pose = (x, y, yaw)
            navigation_arrival_goal_distance = goal_distance
            if voice_override_active:
                voice_arrived = True
                completed_entry = {
                    "destination_id": (
                        voice_last_destination.destination_id
                        if voice_last_destination is not None
                        else None
                    ),
                    "label": (
                        voice_last_label
                        if voice_last_label is not None
                        else None
                    ),
                    "goal": list(goal),
                    "goal_error_m": goal_distance,
                    "control_step": control_step,
                    "pose": [x, y],
                }
                voice_completed_destinations.append(completed_entry)
                if args_cli.semantic and mission_spec is not None:
                    mission_segments.append(
                        {
                            "id": "voice_initial",
                            "label": (
                                voice_last_label
                                if voice_last_label is not None
                                else "语音目的地"
                            ),
                            "kind": "voice_destination",
                            "goal": list(goal),
                            "start_pose": list(mission_segment_start_pose),
                            "reached_pose": [x, y],
                            "goal_error_m": goal_distance,
                            "control_steps": control_step - mission_segment_start_step,
                            "attempts": 1,
                            "voice_text": (
                                voice_initial_transcript.text
                                if voice_initial_transcript is not None
                                else None
                            ),
                        }
                    )
                voice_events.append(
                    {
                        "status": "reached",
                        "destination_id": (
                            voice_last_destination.destination_id
                            if voice_last_destination is not None
                            else None
                        ),
                        "label": (
                            voice_last_label
                            if voice_last_label is not None
                            else None
                        ),
                        "goal": list(goal),
                        "goal_error_m": goal_distance,
                        "control_step": control_step,
                        "pose": [x, y],
                    }
                )
                if args_cli.semantic or args_cli.voice_vlm:
                    voice_waiting = True
                    voice_override_active = False
                    controller.stop()
                    for _ in range(args_cli.stop_policy_steps):
                        policy_step(controller, robot, scene, sim, policy_substeps)
                    print(
                        f"[语音] 已到达 {completed_entry['label']}，原地等待下一个目的地"
                    )
                    speak_reply(
                        f"已到达{completed_entry['label']}，请说下一个目的地。"
                    )
                    continue
                success = True
                break
            if mission_spec is not None:
                current_mission_goal = mission_spec.goals[mission_goal_index]
                record_mission_event(
                    mission_goal_index,
                    "reached",
                    None,
                    control_step,
                    x,
                    y,
                )
                mission_segments.append(
                    {
                        "id": current_mission_goal.goal_id,
                        "label": current_mission_goal.label,
                        "kind": current_mission_goal.kind,
                        "goal": list(goal),
                        "start_pose": list(mission_segment_start_pose),
                        "reached_pose": [x, y],
                        "goal_error_m": goal_distance,
                        "control_steps": control_step - mission_segment_start_step,
                        "attempts": mission_goal_attempts[mission_goal_index] + 1,
                    }
                )
                if mission_goal_index + 1 < len(mission_spec.goals):
                    next_selection = select_reachable_mission_goal(
                        planner,
                        grid,
                        (x, y),
                        mission_spec,
                        target_world[:2],
                        args_cli.standoff,
                        safety_dilation,
                        start_index=mission_goal_index + 1,
                    )
                    record_skipped_goals(next_selection.skipped_goals, control_step, x, y)
                    if (
                        next_selection.goal_index is None
                        or next_selection.path is None
                    ):
                        failure_reason = next_selection.failure_reason or "下一任务目标无法规划路径"
                        break
                    mission_goal_index = next_selection.goal_index
                    next_mission_goal = next_selection.goal
                    goal = next_selection.waypoint
                    global_path = next_selection.path
                    progress_monitor.reset(
                        math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                    )
                    zero_streak = 0
                    mission_segment_start_step = control_step
                    mission_segment_start_pose = (x, y)
                    print(
                        f"[任务] 已到 {current_mission_goal.label}；下一目标 "
                        f"{next_mission_goal.label} -> 停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                        f"路径={path_length(global_path):.2f}m"
                    )
                    continue
            success = True
            break
        if upright < 0.35 or z < 0.10:
            failure_reason = f"机器人失稳: height={z:.2f}, upright={upright:.2f}"
            if mission_spec is not None and not voice_override_active:
                record_mission_event(
                    mission_goal_index,
                    "aborted",
                    failure_reason,
                    control_step,
                    x,
                    y,
                )
            break
        if is_occupied(grid, origin, resolution, x, y):
            collision_steps += 1
            failure_reason = f"机器人进入障碍物 ({x:.2f}, {y:.2f})"
            if mission_spec is not None and not voice_override_active:
                record_mission_event(
                    mission_goal_index,
                    "aborted",
                    failure_reason,
                    control_step,
                    x,
                    y,
                )
            break

        recovery_reason = None
        if manual_active:
            progress_monitor.reset(goal_distance, control_step, yaw)
            zero_streak = 0
        elif progress_monitor.update(control_step, goal_distance, yaw):
            recovery_reason = f"连续 {args_cli.stall_window_steps} 步未接近停靠点"
        elif zero_streak >= args_cli.max_zero_steps:
            recovery_reason = f"DWA 连续 {zero_streak} 步输出零速度"

        if recovery_reason is not None:
            current_mission_goal = (
                mission_spec.goals[mission_goal_index]
                if mission_spec is not None and not voice_override_active
                else None
            )
            failure_reason = None
            if replan_attempts >= args_cli.max_replan_attempts:
                failure_reason = f"{recovery_reason}，重规划次数已用完"
            else:
                next_attempt = replan_attempts + 1
                if voice_override_active:
                    recovery_goal, recovery_path = plan_pose_recovery_route(
                        planner,
                        grid,
                        (x, y),
                        voice_goal_xy,
                        next_attempt,
                        safety_dilation=safety_dilation,
                    )
                elif current_mission_goal is not None and current_mission_goal.kind == "pose":
                    recovery_goal, recovery_path = plan_pose_recovery_route(
                        planner,
                        grid,
                        (x, y),
                        current_mission_goal.pose,
                        next_attempt,
                        safety_dilation=safety_dilation,
                    )
                else:
                    recovery_goal, recovery_path = plan_recovery_route(
                        planner,
                        grid,
                        (x, y),
                        target_world[:2],
                        args_cli.standoff,
                        next_attempt,
                        safety_dilation=safety_dilation,
                    )
                if recovery_goal is None or recovery_path is None:
                    failure_reason = f"{recovery_reason}，且所有备用停靠点均无可行路径"
                else:
                    replan_attempts = next_attempt
                    last_replan_reason = recovery_reason
                    goal = recovery_goal
                    global_path = recovery_path
                    zero_streak = 0
                    progress_monitor.reset(
                        math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                    )
                    print(
                        f"[恢复] {recovery_reason}；第 {replan_attempts} 次重规划 -> "
                        f"停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                        f"路径={path_length(global_path):.2f}m"
                    )

            if failure_reason is not None and current_mission_goal is not None:
                attempt_count = mission_goal_attempts[mission_goal_index]
                retry_goal = None
                retry_path = None
                if attempt_count < current_mission_goal.max_retries:
                    retry_goal, retry_path = plan_mission_goal_route(
                        planner,
                        grid,
                        (x, y),
                        current_mission_goal,
                        target_world[:2],
                        args_cli.standoff,
                        safety_dilation,
                    )
                if retry_goal is not None and retry_path is not None:
                    mission_goal_attempts[mission_goal_index] += 1
                    replan_attempts = 0
                    last_replan_reason = failure_reason
                    goal = retry_goal
                    global_path = retry_path
                    zero_streak = 0
                    progress_monitor.reset(
                        math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                    )
                    record_mission_event(
                        mission_goal_index,
                        "retry",
                        failure_reason,
                        control_step,
                        x,
                        y,
                    )
                    print(
                        f"[任务/重试] {current_mission_goal.label} 第 "
                        f"{mission_goal_attempts[mission_goal_index]} 次重试 -> "
                        f"停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                        f"路径={path_length(global_path):.2f}m"
                    )
                    failure_reason = None
                elif current_mission_goal.on_failure == "skip":
                    skipped_reason = failure_reason
                    skipped_entry = {
                        "goal_index": mission_goal_index,
                        "id": current_mission_goal.goal_id,
                        "label": current_mission_goal.label,
                        "reason": skipped_reason,
                        "control_step": control_step,
                    }
                    mission_skipped_goals.append(skipped_entry)
                    record_mission_event(
                        mission_goal_index,
                        "skipped",
                        skipped_reason,
                        control_step,
                        x,
                        y,
                    )
                    print(f"[任务/跳段] {current_mission_goal.label}: {skipped_reason}")

                    if mission_goal_index + 1 < len(mission_spec.goals):
                        next_selection = select_reachable_mission_goal(
                            planner,
                            grid,
                            (x, y),
                            mission_spec,
                            target_world[:2],
                            args_cli.standoff,
                            safety_dilation,
                            start_index=mission_goal_index + 1,
                        )
                        record_skipped_goals(
                            next_selection.skipped_goals, control_step, x, y
                        )
                        if (
                            next_selection.goal_index is not None
                            and next_selection.path is not None
                        ):
                            mission_goal_index = next_selection.goal_index
                            goal = next_selection.waypoint
                            global_path = next_selection.path
                            replan_attempts = 0
                            zero_streak = 0
                            mission_segment_start_step = control_step
                            mission_segment_start_pose = (x, y)
                            progress_monitor.reset(
                                math.hypot(goal[0] - x, goal[1] - y), control_step, yaw
                            )
                            print(
                                f"[任务] 已跳过 {current_mission_goal.label}；下一目标 "
                                f"{next_selection.goal.label} -> "
                                f"停靠点=({goal[0]:.2f},{goal[1]:.2f}), "
                                f"路径={path_length(global_path):.2f}m"
                            )
                            failure_reason = None
                        else:
                            failure_reason = next_selection.failure_reason
                    else:
                        failure_reason = f"{skipped_reason}，且没有后续任务目标"

            if failure_reason is not None:
                if mission_spec is not None and not voice_override_active:
                    record_mission_event(
                        mission_goal_index,
                        "aborted",
                        failure_reason,
                        control_step,
                        x,
                        y,
                    )
                break

        if manual_active:
            linear_vel, lateral_vel, angular_vel = manual_command
        else:
            dwa_started_at = time.perf_counter()
            linear_vel, angular_vel = dwa.step(global_path, (x, y, yaw))
            if timing_profile is not None:
                timing_profile["dwa_step_s"] += time.perf_counter() - dwa_started_at
            lateral_vel = 0.0
            if abs(linear_vel) < 1e-9 and abs(angular_vel) < 1e-9:
                zero_streak += 1
            else:
                zero_streak = 0

        controller.send_command(linear_vel, angular_vel, lateral_vel=lateral_vel)
        command_history.append((linear_vel, angular_vel))
        policy_started_at = time.monotonic()
        for _ in range(policy_steps_per_control):
            policy_step(
                controller,
                robot,
                scene,
                sim,
                policy_substeps,
                timings=timing_profile,
                state_update=args_cli.nav_state_update,
            )
        policy_loop_wall_s += time.monotonic() - policy_started_at
        if not args_cli.headless:
            frame_started_at = time.monotonic()
            update_follow_camera(robot, sim)
            sim.render()
            if control_step > 0 and control_step % 80 == 0:
                save_viewport_snapshot(
                    sim,
                    args_cli.output_dir / f"gui_navigation_step{control_step:03d}.png",
                    f"导航第 {control_step} 步",
                )
            gui_frame_wall_s += time.monotonic() - frame_started_at

        if control_step % 10 == 0:
            source = "键盘" if manual_active else "自动"
            print(
                f"[导航/{source}] step={control_step:03d} pose=({x:5.2f},{y:5.2f}) "
                f"cmd=({linear_vel:4.2f},{lateral_vel:4.2f},{angular_vel:5.2f}) "
                f"距停靠点={goal_distance:5.2f}m"
            )
        pace_control_step(step_started, local_params.dt)

    navigation_loop_wall_s = time.monotonic() - navigation_loop_started_at
    post_navigation_started_at = time.monotonic()
    pre_stop_x, pre_stop_y, pre_stop_z, pre_stop_yaw, _ = get_pose(robot)
    controller.stop()
    for _ in range(args_cli.stop_policy_steps):
        policy_step(controller, robot, scene, sim, policy_substeps)
    post_stop_x, post_stop_y, post_stop_z, post_stop_yaw, _ = get_pose(robot)
    posture_height_before_stand = get_pose(robot)[2]
    recover_default_stance(
        robot,
        scene,
        sim,
        args_cli.stand_steps,
        substeps=policy_substeps,
        anchor_xy=(post_stop_x, post_stop_y),
    )
    post_navigation_wall_s = time.monotonic() - post_navigation_started_at

    final_x, final_y, final_z, final_yaw, final_upright = get_pose(robot)
    actual_path.append((final_x, final_y))
    final_goal_distance = math.hypot(goal[0] - final_x, goal[1] - final_y)
    final_target_distance = math.hypot(target_truth[0] - final_x, target_truth[1] - final_y)
    if navigation_arrival_pose is None:
        navigation_arrival_pose = (final_x, final_y, final_yaw)
        navigation_arrival_goal_distance = final_goal_distance
    pre_stop_goal_distance = math.hypot(goal[0] - pre_stop_x, goal[1] - pre_stop_y)
    post_stop_goal_distance = math.hypot(goal[0] - post_stop_x, goal[1] - post_stop_y)
    stand_diagnostics = stance_diagnostics(robot)
    if args_cli.semantic or args_cli.voice_vlm:
        if (
            failure_reason is None
            and not voice_waiting
            and not voice_stop_requested
        ):
            failure_reason = "已达到最大控制步数，当前语音目的地未完成"
        success = failure_reason is None and (
            bool(voice_completed_destinations) or voice_stop_requested
        )
    elif voice_override_active:
        success = success and final_goal_distance <= args_cli.goal_tolerance + 0.10
    else:
        success = success and final_goal_distance <= args_cli.goal_tolerance + 0.10
        success = success and localization_error <= 1.0
        if mission_skipped_goals:
            success = False
            if failure_reason is None:
                skipped_labels = ", ".join(item["label"] for item in mission_skipped_goals)
                failure_reason = f"任务跳过了目标: {skipped_labels}，未完整完成"
    if not success and failure_reason is None:
        failure_reason = (
            f"未满足到达/定位条件: goal_error={final_goal_distance:.2f}m, "
            f"localization_error={localization_error:.2f}m"
        )

    metrics = {
        "success": bool(success),
        "failure_reason": failure_reason,
        "instruction": args_cli.instruction,
        "target_color": target_color,
        "decoys": [
            {"position": [x, y, target_truth[2]], "color": color_name}
            for x, y, color_name in decoys
        ],
        "mission": (
            {
                "name": mission_spec.name,
                "description": mission_spec.description,
                "goals": [
                    {
                        "id": goal_spec.goal_id,
                        "kind": goal_spec.kind,
                        "label": goal_spec.label,
                        "pose": list(goal_spec.pose) if goal_spec.pose else None,
                        "standoff_m": goal_spec.standoff,
                        "max_retries": goal_spec.max_retries,
                        "on_failure": goal_spec.on_failure,
                    }
                    for goal_spec in mission_spec.goals
                ],
                "segments": mission_segments,
                "events": mission_events,
                "skipped_goals": mission_skipped_goals,
            }
            if mission_spec is not None
            else None
        ),
        "policy": str(args_cli.policy),
        "vlm_result": str(vlm_result_path),
        "vlm_target_object": selected["result"].get("target_object"),
        "vlm_target_bbox": selected["bbox"],
        "vlm_raw_bbox": selected.get("vlm_raw_bbox"),
        "bbox_source": selected["bbox_source"],
        "selected_scan": (
            Path(selected["record"]["rgb"]).name
            if selected["record"].get("rgb")
            else None
        ),
        "selected_scan_angle_deg": selected["record"].get("angle_deg"),
        "selection_score": selected["score"],
        "vlm_bbox_iou": selected["vlm_bbox_iou"],
        "color_mask_area_px": selected["color_mask_area"],
        "depth_coverage": selected["depth_coverage"],
        "target_world_estimate": list(target_world),
        "target_world_truth": list(target_truth),
        "localization_error_m": localization_error,
        "vlm_instance_tolerance_m": args_cli.vlm_instance_tolerance,
        "start": list(start),
        "standoff_goal": list(goal),
        "standoff_m": args_cli.standoff,
        "arrival_tolerance_m": arrival_tolerance_used,
        "global_path_points": len(global_path),
        "global_path_length_m": path_length(global_path),
        "control_steps": len(command_history),
        "replan_attempts": replan_attempts,
        "stall_events": progress_monitor.stall_events,
        "last_replan_reason": last_replan_reason,
        "simulated_duration_s": len(command_history) * local_params.dt,
        "navigation_loop_wall_s": navigation_loop_wall_s,
        "post_navigation_wall_s": post_navigation_wall_s,
        "mean_control_step_wall_s": navigation_loop_wall_s / max(1, len(command_history)),
        "policy_loop_wall_s": policy_loop_wall_s,
        "gui_frame_wall_s": gui_frame_wall_s,
        "simulation_realtime_factor": (len(command_history) * local_params.dt) / max(1.0e-6, navigation_loop_wall_s),
        "final_pose_xy_yaw": [final_x, final_y, final_yaw],
        "navigation_arrival_pose_xy_yaw": list(navigation_arrival_pose),
        "navigation_arrival_goal_distance_m": navigation_arrival_goal_distance,
        "pre_stop_pose_xy_yaw": [pre_stop_x, pre_stop_y, pre_stop_yaw],
        "pre_stop_goal_distance_m": pre_stop_goal_distance,
        "post_stop_pose_xy_yaw": [post_stop_x, post_stop_y, post_stop_yaw],
        "post_stop_goal_distance_m": post_stop_goal_distance,
        "display_stance_anchor_xy": [post_stop_x, post_stop_y],
        "display_stance_xy_drift_m": math.hypot(final_x - post_stop_x, final_y - post_stop_y),
        "final_height_m": final_z,
        "final_upright": final_upright,
        "posture_height_before_stand_m": posture_height_before_stand,
        "display_stance_height_m": stand_height,
        "final_foot_min_z_m": stand_diagnostics["foot_min_z_m"],
        "final_root_foot_clearance_m": stand_diagnostics["root_foot_clearance_m"],
        "final_joint_target_max_error_rad": stand_diagnostics["joint_target_max_error_rad"],
        "final_goal_distance_m": final_goal_distance,
        "final_target_distance_m": final_target_distance,
        "min_height_m": min(heights) if heights else final_z,
        "min_upright": min(upright_values) if upright_values else final_upright,
        "raw_grid_collision_steps": collision_steps,
        "nav_state_update": args_cli.nav_state_update,
        "mission_events": mission_events,
        "mission_skipped_goals": mission_skipped_goals,
        "voice": {
            "enabled": bool(args_cli.voice_enable),
            "tts_enabled": bool(args_cli.voice_reply),
            "source": args_cli.voice_source if args_cli.voice_enable else None,
            "override_active": voice_override_active,
            "arrived": voice_arrived,
            "waiting": voice_waiting,
            "stopped_by_user": voice_stop_requested,
            "completed_destinations": voice_completed_destinations,
            "final_destination": (
                {
                    "id": voice_last_destination.destination_id,
                    "label": voice_last_label,
                    "goal": list(voice_goal_xy) if voice_goal_xy is not None else None,
                }
                if voice_last_destination is not None
                else None
            ),
            "events": voice_events,
        },
    }
    if timing_profile is not None:
        policy_components_s = sum(
            timing_profile[key]
            for key in (
                "controller_act_s",
                "write_data_to_sim_s",
                "sim_step_s",
                "state_update_s",
            )
        )
        timing_profile["policy_loop_wall_s"] = policy_loop_wall_s
        timing_profile["other_policy_loop_s"] = max(
            0.0, policy_loop_wall_s - policy_components_s
        )
        timing_profile["navigation_other_s"] = max(
            0.0,
            navigation_loop_wall_s - policy_loop_wall_s - timing_profile["dwa_step_s"],
        )
        timing_profile["mean_physics_step_wall_s"] = policy_loop_wall_s / max(
            1, timing_profile["physics_steps"]
        )
        metrics["timing_profile"] = timing_profile

    metrics_path = args_cli.output_dir / "end_to_end_metrics.json"
    trajectory_path = args_cli.output_dir / "end_to_end_trajectory.npz"
    image_path = args_cli.output_dir / "end_to_end_navigation.png"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    np.savez(
        trajectory_path,
        global_path=np.asarray(global_path),
        actual_path=np.asarray(actual_path),
        commands=np.asarray(command_history),
        target_world_estimate=np.asarray(target_world),
        target_world_truth=np.asarray(target_truth),
    )
    try:
        save_visualization(
            grid,
            meta,
            global_path,
            actual_path,
            start,
            target_world[:2],
            goal,
            success,
            image_path,
        )
    except Exception as error:
        print(f"[可视化跳过] {error}")

    save_viewport_snapshot(
        sim,
        args_cli.output_dir / "gui_navigation_final.png",
        "导航结束跟随视角",
    )

    print("-" * 64)
    print(
        f"[结果] success={success}, 控制步={len(command_history)}, 终点误差={final_goal_distance:.3f}m, "
        f"定位误差={localization_error:.3f}m, 最低直立度={metrics['min_upright']:.2f}"
    )
    print(
        f"[站姿] 高度={metrics['final_height_m']:.3f}m, 脚底={metrics['final_foot_min_z_m']:.3f}m, "
        f"关节目标误差={metrics['final_joint_target_max_error_rad']:.3f}rad"
    )
    if mission_spec is not None:
        print(
            f"[任务] 完成段数={len(mission_segments)}/{len(mission_spec.goals)}, "
            f"跳过={len(mission_skipped_goals)}, 总控制步={len(command_history)}"
        )
    if args_cli.semantic or args_cli.voice_vlm:
        print(
            f"[语音] 已完成目的地={len(voice_completed_destinations)}, "
            f"等待下一目的地={voice_waiting}, 停止命令={voice_stop_requested}"
        )
    print(f"[输出] metrics={metrics_path}")
    print(f"[输出] trajectory={trajectory_path}")
    if image_path.exists():
        print(f"[输出] navigation_image={image_path}")
    else:
        print(f"[警告] 导航轨迹图未生成: {image_path}")
    if not success:
        print(f"[失败] {failure_reason}")
    close_vlm_client()
    if voice_service is not None:
        voice_service.close()
        voice_service = None
    if tts_service is not None:
        tts_service.wait_until_idle(timeout_s=5.0)
        tts_service.close()
        tts_service = None
    if not voice_stop_requested:
        hold_gui_window(sim)
    close_and_exit(0 if success else 1)


if __name__ == "__main__":
    main()
