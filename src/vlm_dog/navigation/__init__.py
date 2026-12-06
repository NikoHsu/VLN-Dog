"""导航模块：路径规划（模块 5）。

global_planner ── A* 全局路径
hybrid_a_star ── Hybrid A* (带朝向)
local_planner  ── DWA 局部避障
"""

from importlib import import_module

from .recovery import (
    NavigationProgressMonitor,
    plan_pose_recovery_route,
    plan_recovery_route,
)

_LAZY_EXPORTS = {
    "AStarPlanner": (".global_planner", "AStarPlanner"),
    "HybridAStarPlanner": (".hybrid_a_star", "HybridAStarPlanner"),
    "DWAPlanner": (".local_planner", "DWAPlanner"),
}


def __getattr__(name: str):
    """按需导入 scipy 等规划依赖，保持恢复逻辑可独立测试。"""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "AStarPlanner",
    "HybridAStarPlanner",
    "DWAPlanner",
    "NavigationProgressMonitor",
    "plan_pose_recovery_route",
    "plan_recovery_route",
]
