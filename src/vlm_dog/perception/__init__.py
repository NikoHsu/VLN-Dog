"""感知模块：相机采集 + VLM 视觉语言理解。

模块 2-4: 传感器 → 图像获取 → VLM 推理 → 目标定位
"""

from importlib import import_module

from .localization import (
    bbox_is_reliable,
    camera_to_world,
    is_registered_target_match,
    locate_target_from_bbox,
    normalize_bbox,
    standoff_point,
)

_LAZY_EXPORTS = {
    "CameraSensor": (".camera", "CameraSensor"),
    "VLMInterface": (".vlm_interface", "VLMInterface"),
}


def __getattr__(name: str):
    """按需导入重依赖模块，让纯 NumPy 定位测试无需加载 torch。"""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "CameraSensor",
    "VLMInterface",
    "bbox_is_reliable",
    "camera_to_world",
    "is_registered_target_match",
    "locate_target_from_bbox",
    "normalize_bbox",
    "standoff_point",
]
