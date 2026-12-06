"""固定目的地注册表与中文语音命令解析。"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Tuple

import yaml

from vlm_dog.perception.localization import standoff_point

SUPPORTED_DESTINATION_KINDS = {"pose", "target"}
SUPPORTED_COLORS = {"red", "blue", "green", "yellow"}

COMMAND_PREFIXES = (
    "请带我去",
    "麻烦带我去",
    "带我去",
    "请导航到",
    "导航到",
    "请前往",
    "我想去",
    "我要去",
    "请去",
    "前往",
    "去",
    "到",
)
COMMAND_SUFFIXES = (
    "旁边",
    "那里",
    "这边",
    "那儿",
    "吧",
    "谢谢",
)
STOP_COMMANDS = {
    "停止",
    "停下",
    "结束",
    "结束导航",
    "退出",
    "退出导航",
    "退出语音导航",
    "不用了",
    "取消",
}


class DestinationNotFoundError(ValueError):
    """语音文本中没有匹配到已注册目的地。"""


@dataclass(frozen=True)
class Destination:
    destination_id: str
    label: str
    aliases: tuple[str, ...]
    kind: str
    pose: Tuple[float, float] | None = None
    target: Tuple[float, float, float] | None = None
    standoff: float = 0.9
    color: str | None = None
    vlm_target: Tuple[float, float, float] | None = None
    vlm_instruction: str | None = None
    vlm_enabled: bool = True
    instances: tuple["DestinationInstance", ...] = ()
    description: str = ""


@dataclass(frozen=True)
class DestinationInstance:
    instance_id: str
    approach: Tuple[float, float]
    vlm_target: Tuple[float, float, float] | None = None
    description: str = ""
    label: str = ""


def _finite_pair(value: Any, label: str) -> Tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} 必须是 [x, y]")
    return float(value[0]), float(value[1])


def _finite_triple(value: Any, label: str) -> Tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} 必须是 [x, y, z]")
    return float(value[0]), float(value[1]), float(value[2])


def normalize_command_text(text: str) -> str:
    """去掉中文口语前缀、尾部语气词和标点，便于别名匹配。"""
    value = str(text).strip().casefold()
    value = re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()]+", "", value)
    for prefix in COMMAND_PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    for suffix in COMMAND_SUFFIXES:
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value


def is_stop_command(text: str) -> bool:
    """判断文本是否是结束当前语音导航会话的命令。"""
    return normalize_command_text(text) in STOP_COMMANDS


_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _parse_chinese_number(value: str) -> int | None:
    if not value:
        return None
    if "十" not in value:
        if len(value) != 1 or value not in _CN_DIGITS:
            return None
        return _CN_DIGITS[value]
    tens_text, ones_text = value.split("十", 1)
    tens = 1 if not tens_text else _CN_DIGITS.get(tens_text)
    ones = 0 if not ones_text else _CN_DIGITS.get(ones_text)
    if tens is None or ones is None:
        return None
    return tens * 10 + ones


def parse_ordinal(text: str) -> int | None:
    """解析“第3个 / 三号 / 第三间”等实例编号。"""
    normalized = normalize_command_text(text)
    patterns = (
        (r"第([0-9]+)", "arabic"),
        (r"([0-9]+)号", "arabic"),
        (r"第([零一二两三四五六七八九十]+)", "chinese"),
        (r"([零一二两三四五六七八九十]+)号", "chinese"),
    )
    for pattern, kind in patterns:
        match = re.search(pattern, normalized)
        if match is None:
            continue
        value = match.group(1)
        ordinal = int(value) if kind == "arabic" else _parse_chinese_number(value)
        if ordinal is not None and ordinal > 0:
            return ordinal
    return None


def _normalized_aliases(destination: Destination) -> Iterable[str]:
    yield destination.destination_id.casefold()
    yield normalize_command_text(destination.label)
    for alias in destination.aliases:
        yield normalize_command_text(alias)


def _load_destination(value: Any, index: int) -> Destination:
    if not isinstance(value, dict):
        raise ValueError(f"destinations[{index}] 必须是 mapping")
    destination_id = str(value.get("id", "")).strip()
    if not destination_id:
        raise ValueError(f"destinations[{index}].id 不能为空")
    label = str(value.get("label", "")).strip()
    if not label:
        raise ValueError(f"destinations[{index}].label 不能为空")

    raw_aliases = value.get("aliases", [])
    if not isinstance(raw_aliases, list) or not raw_aliases:
        raise ValueError(f"destinations[{index}].aliases 必须是非空列表")
    aliases = tuple(str(alias).strip() for alias in raw_aliases if str(alias).strip())
    if not aliases:
        raise ValueError(f"destinations[{index}].aliases 必须是非空列表")

    kind = str(value.get("kind", "")).strip().lower()
    if kind not in SUPPORTED_DESTINATION_KINDS:
        raise ValueError(
            f"destinations[{index}].kind 必须是 {sorted(SUPPORTED_DESTINATION_KINDS)}"
        )

    description = str(value.get("description", "")).strip()
    raw_vlm_target = value.get("vlm_target")
    vlm_target = (
        _finite_triple(raw_vlm_target, f"destinations[{index}].vlm_target")
        if raw_vlm_target is not None
        else None
    )
    vlm_instruction = str(value.get("vlm_instruction", "")).strip() or None
    vlm_enabled = bool(value.get("vlm_enabled", True))
    raw_instances = value.get("instances", [])
    if not isinstance(raw_instances, list):
        raise ValueError(f"destinations[{index}].instances 必须是列表")
    instances = []
    instance_ids = set()
    for instance_index, raw_instance in enumerate(raw_instances):
        if not isinstance(raw_instance, dict):
            raise ValueError(
                f"destinations[{index}].instances[{instance_index}] 必须是 mapping"
            )
        instance_id = str(raw_instance.get("id", "")).strip()
        if not instance_id or instance_id in instance_ids:
            raise ValueError(
                f"destinations[{index}].instances[{instance_index}].id 缺失或重复"
            )
        instance_ids.add(instance_id)
        approach = _finite_pair(
            raw_instance.get("approach"),
            f"destinations[{index}].instances[{instance_index}].approach",
        )
        raw_instance_vlm_target = raw_instance.get("vlm_target")
        instance_vlm_target = (
            _finite_triple(
                raw_instance_vlm_target,
                f"destinations[{index}].instances[{instance_index}].vlm_target",
            )
            if raw_instance_vlm_target is not None
            else None
        )
        instance_label = str(raw_instance.get("label", "")).strip()
        instances.append(
            DestinationInstance(
                instance_id=instance_id,
                approach=approach,
                vlm_target=instance_vlm_target,
                description=str(raw_instance.get("description", "")).strip(),
                label=instance_label,
            )
        )
    if kind == "pose":
        pose = _finite_pair(value.get("pose"), f"destinations[{index}].pose")
        return Destination(
            destination_id,
            label,
            aliases,
            kind,
            pose=pose,
            vlm_target=vlm_target,
            vlm_instruction=vlm_instruction,
            vlm_enabled=vlm_enabled,
            instances=tuple(instances),
            description=description,
        )

    target = _finite_triple(value.get("target"), f"destinations[{index}].target")
    standoff = float(value.get("standoff", 0.9))
    if standoff <= 0.0:
        raise ValueError(f"destinations[{index}].standoff 必须大于 0")
    color = str(value.get("color", "")).strip().lower()
    if color not in SUPPORTED_COLORS:
        raise ValueError(
            f"destinations[{index}].color 必须是 {sorted(SUPPORTED_COLORS)}"
        )
    return Destination(
        destination_id,
        label,
        aliases,
        kind,
        target=target,
        standoff=standoff,
        color=color,
        vlm_target=vlm_target,
        vlm_instruction=vlm_instruction,
        vlm_enabled=vlm_enabled,
        instances=tuple(instances),
        description=description,
    )


def load_destinations(path: str | Path) -> tuple[Destination, ...]:
    """读取并校验固定目的地注册表。"""
    destination_path = Path(path).expanduser().resolve()
    with destination_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("目的地配置顶层必须是 mapping")
    if int(config.get("schema_version", 1)) != 1:
        raise ValueError("只支持 schema_version=1")
    raw_destinations = config.get("destinations")
    if not isinstance(raw_destinations, list) or not raw_destinations:
        raise ValueError("destinations 必须是非空列表")

    destinations = tuple(
        _load_destination(value, index)
        for index, value in enumerate(raw_destinations)
    )
    ids = [item.destination_id for item in destinations]
    if len(ids) != len(set(ids)):
        raise ValueError("目的地 id 不能重复")

    aliases = {}
    for destination in destinations:
        for alias in _normalized_aliases(destination):
            if not alias:
                continue
            if alias in aliases and aliases[alias] != destination.destination_id:
                raise ValueError(
                    f"目的地别名冲突: {alias!r} 同时属于 "
                    f"{aliases[alias]!r} 和 {destination.destination_id!r}"
                )
            aliases[alias] = destination.destination_id
    return destinations


class DestinationRegistry:
    """按中文命令查找固定目的地。"""

    def __init__(self, destinations: Iterable[Destination]):
        self.destinations = tuple(destinations)
        self._by_id = {item.destination_id: item for item in self.destinations}
        self._by_alias = {}
        for destination in self.destinations:
            for alias in _normalized_aliases(destination):
                if alias:
                    self._by_alias[alias] = destination

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DestinationRegistry":
        return cls(load_destinations(path))

    def get(self, destination_id: str) -> Destination:
        try:
            return self._by_id[destination_id]
        except KeyError as error:
            raise KeyError(f"未注册的目的地 id: {destination_id}") from error

    def resolve(self, text: str) -> Destination:
        normalized = normalize_command_text(text)
        if not normalized:
            raise DestinationNotFoundError("语音命令为空")

        exact = self._by_alias.get(normalized)
        if exact is not None:
            return exact

        matches = [
            (alias, destination)
            for alias, destination in self._by_alias.items()
            if len(alias) >= 2 and alias in normalized
        ]
        if matches:
            matches.sort(key=lambda item: len(item[0]), reverse=True)
            return matches[0][1]

        labels = "、".join(item.label for item in self.destinations)
        raise DestinationNotFoundError(f"没有识别到目的地: {text!r}；可用目的地: {labels}")

    def resolve_with_instance(
        self, text: str
    ) -> tuple[Destination, DestinationInstance | None]:
        """解析目的地，并在支持编号实例时返回用户指定的实例。"""
        destination = self.resolve(text)
        if not destination.instances:
            return destination, None
        normalized = normalize_command_text(text)
        for instance in destination.instances:
            names = (instance.instance_id, instance.label)
            for name in names:
                normalized_name = normalize_command_text(name)
                if len(normalized_name) >= 2 and normalized_name in normalized:
                    return destination, instance
        ordinal = parse_ordinal(normalized)
        if ordinal is None:
            return destination, None
        if ordinal > len(destination.instances):
            raise DestinationNotFoundError(
                f"{destination.label}目前只有 {len(destination.instances)} 个"
            )
        return destination, destination.instances[ordinal - 1]

    def label_summary(self) -> str:
        return "、".join(item.label for item in self.destinations)


def destination_waypoint(
    destination: Destination,
    robot_xy: Tuple[float, float],
    preferred_instance: DestinationInstance | None = None,
):
    """把目的地转换为当前机器人位姿下的 A* 目标点。"""
    if destination.instances:
        nearest = preferred_instance or min(
            destination.instances,
            key=lambda instance: math.hypot(
                instance.approach[0] - robot_xy[0],
                instance.approach[1] - robot_xy[1],
            ),
        )
        return nearest.approach
    if destination.kind == "pose":
        return destination.pose
    if destination.kind == "target":
        if destination.target is None:
            raise ValueError(f"目标目的地缺少 target: {destination.destination_id}")
        return standoff_point(
            destination.target[:2],
            robot_xy,
            destination.standoff,
        )
    raise ValueError(f"不支持的目的地类型: {destination.kind}")


def nearest_instance_to(
    destination: Destination,
    point_xy: Tuple[float, float],
    preferred_instance: DestinationInstance | None = None,
) -> DestinationInstance | None:
    """按空间距离返回离给定点最近的地标实例。"""
    if destination.instances:
        return preferred_instance or min(
            destination.instances,
            key=lambda instance: math.hypot(
                instance.approach[0] - point_xy[0],
                instance.approach[1] - point_xy[1],
            ),
        )
    if destination.pose is not None:
        return DestinationInstance(
            "default",
            destination.pose,
            vlm_target=destination.vlm_target,
        )
    return None


def select_nearest_reachable_instance(
    destination: Destination,
    robot_xy: Tuple[float, float],
    planner=None,
    grid=None,
    safety_dilation: int = 1,
    preferred_instance: DestinationInstance | None = None,
):
    """选择离当前位置最近且可规划到达的实例，返回 (instance, path)。"""
    instances = destination.instances
    if not instances:
        waypoint = destination_waypoint(destination, robot_xy, preferred_instance)
        if waypoint is None:
            return None, None
        path = (
            planner.plan(grid, robot_xy, waypoint, safety_dilation=safety_dilation)
            if planner is not None and grid is not None
            else [robot_xy, waypoint]
        )
        instance = nearest_instance_to(destination, robot_xy, preferred_instance)
        return (instance, path) if path else (None, None)

    ordered = (
        [preferred_instance]
        if preferred_instance is not None
        else sorted(
            instances,
            key=lambda instance: math.hypot(
                instance.approach[0] - robot_xy[0],
                instance.approach[1] - robot_xy[1],
            ),
        )
    )
    for instance in ordered:
        path = (
            planner.plan(
                grid,
                robot_xy,
                instance.approach,
                safety_dilation=safety_dilation,
            )
            if planner is not None and grid is not None
            else [robot_xy, instance.approach]
        )
        if path:
            return instance, path
    return None, None
