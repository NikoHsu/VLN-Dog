"""相机传感器接口（模块 2）。

从 Isaac Sim 中获取 Go2 的 RGB 和深度图像，转换为 numpy 数组供后续处理。
"""

import numpy as np
from typing import Optional, Tuple


class CameraSensor:
    """Isaac Sim RGB-D 相机封装。

    挂载位置: Go2 base 前方 0.35m，高度 0.05m（见 config/robot.yaml）。

    使用方式::

        cam = CameraSensor(env)
        rgb, depth = cam.capture()
    """

    def __init__(
        self,
        resolution: Tuple[int, int] = (640, 480),
        fov: float = 90.0,
        position: Tuple[float, float, float] = (0.35, 0.0, 0.05),
    ):
        self.resolution = resolution
        self.fov = fov
        self.position = position
        self._env = None  # Isaac Lab env, 运行时注入

    def attach(self, env):
        """绑定 Isaac Lab 环境。"""
        self._env = env
        # TODO: 在 Isaac Sim stage 中创建或配置相机 prim
        # 使用 env.scene 或直接操作 USD stage

    def capture(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """获取当前帧的 RGB 和深度图像。

        Returns:
            (rgb, depth): RGB uint8 (H, W, 3), depth float32 (H, W) in meters.
            若环境未初始化则返回 (None, None)。
        """
        if self._env is None:
            return None, None

        # TODO: 从 Isaac Sim 渲染相机获取图像
        # rgb = self._env.scene[...].data.output[...]
        # depth = ...
        raise NotImplementedError("请完成 CameraSensor.capture() 集成 Isaac Sim 相机")
