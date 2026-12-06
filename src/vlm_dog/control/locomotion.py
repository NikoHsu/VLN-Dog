"""Go2 预训练 locomotion policy 的推理封装（模块 6）。"""

from pathlib import Path

import torch


GO2_POLICY_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)


class LocomotionController:
    """加载 TorchScript Go2 策略，并把速度指令转换为关节位置目标。

    策略观测顺序（48 维）:
        base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3) +
        velocity_command(3) + joint_pos_rel(12) + joint_vel_rel(12) +
        previous_action(12)

    策略输出 12 维动作，关节目标为:
        default_joint_pos + action * action_scale
    """

    def __init__(
        self,
        policy_path,
        action_scale: float = 0.25,
        policy_dt: float = 0.02,
        device: str = "cuda:0",
        max_linear_accel: float = 1.2,
        max_lateral_accel: float = 1.0,
        max_angular_accel: float = 3.0,
        policy_joint_names=None,
    ):
        self.policy_path = Path(policy_path)
        self.action_scale = float(action_scale)
        self.policy_dt = float(policy_dt)
        self.max_linear_accel = max(0.0, float(max_linear_accel))
        self.max_lateral_accel = max(0.0, float(max_lateral_accel))
        self.max_angular_accel = max(0.0, float(max_angular_accel))
        self.policy_joint_names = list(policy_joint_names) if policy_joint_names else None
        self.device = torch.device(device)
        self._policy = torch.jit.load(str(self.policy_path), map_location=self.device)
        self._policy.eval()
        self._robot = None
        self._default_joint_pos = None
        self._default_joint_vel = None
        self._previous_action = None
        self._command = None
        self._target_command = None
        self._policy_from_robot = None
        self._robot_from_policy = None

    @property
    def attached(self) -> bool:
        return self._robot is not None

    @property
    def command(self):
        if self._command is None:
            return (0.0, 0.0, 0.0)
        return tuple(float(value) for value in self._command[0].detach().cpu())

    @property
    def target_command(self):
        if self._target_command is None:
            return self.command
        return tuple(float(value) for value in self._target_command[0].detach().cpu())

    def attach(self, robot):
        """绑定 Isaac Lab Articulation，并初始化策略内部状态。"""
        self._robot = robot
        self._default_joint_pos = robot.data.default_joint_pos.clone()
        self._default_joint_vel = robot.data.default_joint_vel.clone()
        robot_joint_names = list(robot.data.joint_names)
        if self.policy_joint_names is not None:
            missing = sorted(set(self.policy_joint_names) - set(robot_joint_names))
            if missing:
                raise ValueError(f"策略关节在机器人上不存在: {missing}")
            self._policy_from_robot = [
                robot_joint_names.index(name) for name in self.policy_joint_names
            ]
            self._robot_from_policy = [
                self.policy_joint_names.index(name) for name in robot_joint_names
            ]
        else:
            self._policy_from_robot = list(range(len(robot_joint_names)))
            self._robot_from_policy = list(range(len(robot_joint_names)))
        joint_count = self._default_joint_pos.shape[1]
        self._previous_action = torch.zeros(
            (robot.num_instances, joint_count), dtype=torch.float32, device=robot.device
        )
        self._command = torch.zeros((robot.num_instances, 3), dtype=torch.float32, device=robot.device)
        self._target_command = torch.zeros_like(self._command)
        self._policy.to(robot.device)
        self._policy.eval()

    def reset(self):
        """清空动作历史与速度指令。"""
        self._require_attached()
        self._previous_action.zero_()
        self._command.zero_()
        self._target_command.zero_()

    def send_command(
        self,
        linear_vel: float,
        angular_vel: float,
        lateral_vel: float = 0.0,
        immediate: bool = False,
    ):
        """设置机器人坐标系目标速度 (vx, vy, wz)。

        默认按 ``max_*_accel`` 在每次策略推理时逼近目标，避免规划器每 0.1 s
        突然切换 0.7 m/s 造成抬腿/压腿。``immediate=True`` 可绕过斜坡，
        仅用于停止或明确需要瞬态指令的场景。
        """
        self._require_attached()
        command = torch.tensor(
            [linear_vel, lateral_vel, angular_vel], dtype=torch.float32, device=self._robot.device
        )
        self._target_command[0].copy_(command.clamp(-1.0, 1.0))
        if immediate:
            self._command[0].copy_(self._target_command[0])

    def _advance_command(self):
        """按策略周期对速度指令做加速度限幅。"""
        if self.max_linear_accel > 0.0:
            delta = self._target_command[:, 0] - self._command[:, 0]
            self._command[:, 0] += delta.clamp(
                -self.max_linear_accel * self.policy_dt,
                self.max_linear_accel * self.policy_dt,
            )
        else:
            self._command[:, 0].copy_(self._target_command[:, 0])
        if self.max_lateral_accel > 0.0:
            delta = self._target_command[:, 1] - self._command[:, 1]
            self._command[:, 1] += delta.clamp(
                -self.max_lateral_accel * self.policy_dt,
                self.max_lateral_accel * self.policy_dt,
            )
        else:
            self._command[:, 1].copy_(self._target_command[:, 1])
        if self.max_angular_accel > 0.0:
            delta = self._target_command[:, 2] - self._command[:, 2]
            self._command[:, 2] += delta.clamp(
                -self.max_angular_accel * self.policy_dt,
                self.max_angular_accel * self.policy_dt,
            )
        else:
            self._command[:, 2].copy_(self._target_command[:, 2])

    def stop(self, immediate: bool = False):
        """停车；默认仍走加速度限幅，避免高速行走后瞬间抱死导致塌腿。"""
        self.send_command(0.0, 0.0, immediate=immediate)

    def compute_observation(self):
        self._require_attached()
        data = self._robot.data
        joint_pos = data.joint_pos[:, self._policy_from_robot]
        joint_vel = data.joint_vel[:, self._policy_from_robot]
        default_joint_pos = self._default_joint_pos[:, self._policy_from_robot]
        default_joint_vel = self._default_joint_vel[:, self._policy_from_robot]
        return torch.cat(
            (
                data.root_lin_vel_b,
                data.root_ang_vel_b,
                data.projected_gravity_b,
                self._command,
                joint_pos - default_joint_pos,
                joint_vel - default_joint_vel,
                self._previous_action,
            ),
            dim=-1,
        )

    def compute_action(self):
        """运行一次策略，返回绝对关节位置目标。"""
        self._require_attached()
        observation = self.compute_observation()
        if observation.shape[1] != 48:
            raise RuntimeError(f"策略观测维度应为 48，实际为 {observation.shape[1]}")
        with torch.no_grad():
            action = self._policy(observation)
        if action.shape[1] != self._default_joint_pos.shape[1]:
            raise RuntimeError(f"策略动作维度应为 12，实际为 {action.shape[1]}")
        self._previous_action.copy_(action)
        robot_action = action[:, self._robot_from_policy]
        return self._default_joint_pos + robot_action * self.action_scale

    def act(self):
        """计算动作并写入 Articulation 的关节位置目标。"""
        self._require_attached()
        self._advance_command()
        target = self.compute_action()
        self._robot.set_joint_position_target(target)
        return target

    def _require_attached(self):
        if self._robot is None:
            raise RuntimeError("LocomotionController 尚未 attach() 到机器人")
