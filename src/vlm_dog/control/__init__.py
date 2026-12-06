"""控制模块：Isaac Lab Go2 locomotion policy 推理（模块 6）。"""

from .locomotion import GO2_POLICY_JOINT_NAMES, LocomotionController
from .robot_profiles import RobotProfile, get_robot_profile, load_robot_profiles

__all__ = [
    "GO2_POLICY_JOINT_NAMES",
    "LocomotionController",
    "RobotProfile",
    "get_robot_profile",
    "load_robot_profiles",
]
