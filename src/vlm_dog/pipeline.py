"""主 Pipeline：串联 VLM 感知 → 导航规划 → 运动控制（模块 6）。

完整闭环：收到自然语言指令 → VLM 场景理解 → 目标定位 →
A* + DWA 路径规划 → Isaac Lab Go2 运动控制。
"""

import time
from pathlib import Path
from typing import Tuple

import numpy as np

from .perception import CameraSensor, VLMInterface
from .navigation import AStarPlanner, DWAPlanner, DWAParams
from .control import LocomotionController

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "checkpoints/go2_flat/physx_policy.pt"


class VLMDogPipeline:
    """VLM 机器狗导航主流程。

    使用方式::

        pipeline = VLMDogPipeline()
        pipeline.setup(env)                       # 绑定 Isaac Lab 环境
        pipeline.run(instruction="去厨房门口")    # 执行导航
    """

    def __init__(
        self,
        config_dir: str = "config",
        policy_path: str | Path | None = None,
    ):
        # 感知
        self.camera = CameraSensor()
        self.vlm = VLMInterface(f"{config_dir}/vlm.yaml")

        # 导航
        self.global_planner = AStarPlanner()
        self.local_planner = DWAPlanner()

        # 控制
        self.controller = LocomotionController(
            Path(policy_path) if policy_path is not None else DEFAULT_POLICY_PATH
        )

        # 状态
        self._instruction: str = ""
        self._global_path = []
        self._map: np.ndarray | None = None  # 2D 占用栅格

    def setup(self, env):
        """绑定 Isaac Lab 环境，初始化各模块。"""
        self.camera.attach(env)
        self.controller.attach(env)
        print("[Pipeline] 环境绑定完成。")
        print("[Pipeline] 提示: 请先调用 pipeline.vlm.load_model() 加载 VLM。")

    def run(self, instruction: str, max_steps: int = 500) -> bool:
        """执行一次导航任务。

        Args:
            instruction: 自然语言指令，如 "去红色箱子旁边"
            max_steps: 最大控制步数（防止无限循环）

        Returns:
            True 表示成功到达目标，False 表示失败。
        """
        self._instruction = instruction
        print(f"[Pipeline] 收到指令: {instruction}")

        for step in range(max_steps):
            t0 = time.time()

            # 1. 获取传感器数据
            rgb, depth = self.camera.capture()
            if rgb is None or depth is None:
                print(f"[Pipeline] 步骤 {step}: 传感器未就绪，等待...")
                time.sleep(0.1)
                continue

            # 2. VLM 推理 (每 N 帧执行一次以节省算力)
            vlm_result = None
            if step % 5 == 0:
                vlm_result = self.vlm.query(images=[rgb], instruction=instruction)
                print(f"[Pipeline] VLM: action={vlm_result['action']}, target={vlm_result.get('target_object')}")

                # 检查是否到达
                if vlm_result.get("action") == "stop":
                    print("[Pipeline] VLM 判定已到达目标。")
                    self.controller.stop()
                    return True

                # 有目标 → 更新全局路径
                if vlm_result.get("target_direction"):
                    goal_xy = self._estimate_goal(
                        vlm_result, self._get_robot_pose(), depth
                    )
                    self._global_path = self.global_planner.plan(
                        self._map or self._build_dummy_map(), (0, 0), goal_xy
                    )

            # 3. 局部规划 → 速度指令
            robot_pose = self._get_robot_pose()
            cmd_vel = self.local_planner.step(
                global_path=self._global_path,
                robot_pose=robot_pose,
                depth_map=depth,
            )

            # 4. 执行运动控制
            self.controller.send_command(*cmd_vel)

            dt = time.time() - t0
            if step % 20 == 0:
                print(f"[Pipeline] 步骤 {step}/{max_steps}, cmd_vel=({cmd_vel[0]:.2f},{cmd_vel[1]:.2f}), dt={dt:.3f}s")

        print(f"[Pipeline] 达到最大步数 {max_steps}，任务终止。")
        self.controller.stop()
        return False

    def _get_robot_pose(self) -> Tuple[float, float, float]:
        """获取机器人当前位姿 (x, y, yaw)。"""
        # TODO: 从 Isaac Lab env 获取
        return (0.0, 0.0, 0.0)

    def _estimate_goal(
        self, vlm_result: dict, robot_pose: Tuple[float, float, float], depth: np.ndarray
    ) -> Tuple[float, float]:
        """VLM 输出 + 深度图 → 3D 目标 → 2D 世界坐标。

        TODO: 实现从 VLM 输出 (方向+距离) + 深度图投影到世界坐标的完整逻辑。
        """
        # 占位: 假设前方 3m
        x, y, yaw = robot_pose
        return (x + 3.0 * np.cos(yaw), y + 3.0 * np.sin(yaw))

    @staticmethod
    def _build_dummy_map(size: int = 200) -> np.ndarray:
        """构建空白地图占位。"""
        return np.zeros((size, size), dtype=np.uint8)
