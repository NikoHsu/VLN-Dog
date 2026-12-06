"""机器人资产、策略和控制参数的模块化配置。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_ASSETS = {"go2", "spot"}


@dataclass(frozen=True)
class RobotProfile:
    profile_id: str
    display_name: str
    asset: str
    policy: str
    action_scale: float
    physics_dt: float
    policy_dt: float
    settle_steps: int
    initial_height: float
    camera_parent: str
    camera_pos: tuple[float, float, float]
    camera_rot: tuple[float, float, float, float]
    follow_camera_distance: float
    follow_camera_height: float
    follow_camera_side: float
    follow_camera_lookahead: float
    follow_camera_look_height: float
    scan_turn_mode: str
    scan_turn_angular_vel: float
    scan_turn_tolerance_rad: float
    scan_turn_max_seconds: float
    scan_settle_policy_steps: int
    stance_overrides: tuple[tuple[str, float], ...] = ()
    foot_body_pattern: str = ".*_foot"
    default_max_linear_vel: float = 0.5
    safety_dilation_cells: int = 6


def _triple(value: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} 必须是 [x, y, z]")
    return float(value[0]), float(value[1]), float(value[2])


def _quad(value: Any, label: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{label} 必须是 [w, x, y, z]")
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def _load_profile(profile_id: str, value: Any) -> RobotProfile:
    if not isinstance(value, dict):
        raise ValueError(f"profiles.{profile_id} 必须是 mapping")
    asset = str(value.get("asset", "")).strip().lower()
    if asset not in SUPPORTED_ASSETS:
        raise ValueError(f"profiles.{profile_id}.asset 必须是 {sorted(SUPPORTED_ASSETS)}")
    display_name = str(value.get("display_name", profile_id)).strip()
    policy = str(value.get("policy", "")).strip()
    if not policy:
        raise ValueError(f"profiles.{profile_id}.policy 不能为空")
    action_scale = float(value.get("action_scale", 0.0))
    physics_dt = float(value.get("physics_dt", 0.0))
    policy_dt = float(value.get("policy_dt", 0.0))
    settle_steps = int(value.get("settle_steps", 0))
    initial_height = float(value.get("initial_height", 0.0))
    if action_scale <= 0.0:
        raise ValueError(f"profiles.{profile_id}.action_scale 必须大于 0")
    if physics_dt <= 0.0 or policy_dt <= 0.0:
        raise ValueError(f"profiles.{profile_id} 的 dt 必须大于 0")
    if initial_height <= 0.0:
        raise ValueError(f"profiles.{profile_id}.initial_height 必须大于 0")
    if settle_steps <= 0:
        raise ValueError(f"profiles.{profile_id}.settle_steps 必须大于 0")

    raw_overrides = value.get("stance_overrides", {})
    if not isinstance(raw_overrides, dict):
        raise ValueError(f"profiles.{profile_id}.stance_overrides 必须是 mapping")
    overrides = tuple(
        (str(name), float(angle)) for name, angle in raw_overrides.items()
    )
    scan_turn_mode = str(value.get("scan_turn_mode", "teleport")).strip().lower()
    if scan_turn_mode not in {"teleport", "policy"}:
        raise ValueError(f"profiles.{profile_id}.scan_turn_mode 必须是 teleport/policy")
    safety_dilation_cells = int(value.get("safety_dilation_cells", 6))
    if safety_dilation_cells <= 0:
        raise ValueError(f"profiles.{profile_id}.safety_dilation_cells 必须大于 0")
    return RobotProfile(
        profile_id=profile_id,
        display_name=display_name,
        asset=asset,
        policy=policy,
        action_scale=action_scale,
        physics_dt=physics_dt,
        policy_dt=policy_dt,
        settle_steps=settle_steps,
        initial_height=initial_height,
        camera_parent=str(value.get("camera_parent", "")).strip(),
        camera_pos=_triple(value.get("camera_pos"), f"profiles.{profile_id}.camera_pos"),
        camera_rot=_quad(value.get("camera_rot"), f"profiles.{profile_id}.camera_rot"),
        follow_camera_distance=float(value.get("follow_camera_distance", 3.0)),
        follow_camera_height=float(value.get("follow_camera_height", 1.0)),
        follow_camera_side=float(value.get("follow_camera_side", 0.0)),
        follow_camera_lookahead=float(value.get("follow_camera_lookahead", 0.35)),
        follow_camera_look_height=float(value.get("follow_camera_look_height", 0.22)),
        scan_turn_mode=scan_turn_mode,
        scan_turn_angular_vel=float(value.get("scan_turn_angular_vel", 0.6)),
        scan_turn_tolerance_rad=float(value.get("scan_turn_tolerance_rad", 0.06)),
        scan_turn_max_seconds=float(value.get("scan_turn_max_seconds", 6.0)),
        scan_settle_policy_steps=int(value.get("scan_settle_policy_steps", 15)),
        stance_overrides=overrides,
        foot_body_pattern=str(value.get("foot_body_pattern", ".*_foot")),
        default_max_linear_vel=float(value.get("default_max_linear_vel", 0.5)),
        safety_dilation_cells=safety_dilation_cells,
    )


def load_robot_profiles(path: str | Path) -> dict[str, RobotProfile]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("机器人配置顶层必须是 mapping")
    if int(config.get("schema_version", 1)) != 1:
        raise ValueError("只支持 schema_version=1")
    raw_profiles = config.get("profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise ValueError("profiles 必须是非空 mapping")
    profiles = {
        str(profile_id): _load_profile(str(profile_id), value)
        for profile_id, value in raw_profiles.items()
    }
    return profiles


def get_robot_profile(path: str | Path, profile_id: str) -> RobotProfile:
    profiles = load_robot_profiles(path)
    try:
        return profiles[profile_id]
    except KeyError as error:
        raise KeyError(
            f"未知机器人 {profile_id!r}，可用: {sorted(profiles)}"
        ) from error
