"""vlm-dog: VLM 驱动的四足机器狗导航项目。

三层架构：
    perception  ── 相机数据采集 + VLM 场景理解
    navigation  ── 全局 A* + 局部 DWA 路径规划
    control     ── Isaac Lab Go2 locomotion policy
"""

__version__ = "0.1.0"
