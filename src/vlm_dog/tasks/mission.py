"""固定场景任务清单的加载与校验。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_COLORS = {"red", "blue", "green", "yellow"}
SUPPORTED_GOAL_KINDS = {"pose", "tracked_target"}
SUPPORTED_FAILURE_ACTIONS = {"abort", "skip"}


@dataclass(frozen=True)
class MissionScene:
    start: tuple[float, float]
    instruction: str
    target_color: str
    target: tuple[float, float, float]
    decoys: tuple[tuple[float, float, str], ...]


@dataclass(frozen=True)
class MissionGoal:
    goal_id: str
    kind: str
    label: str
    pose: tuple[float, float] | None = None
    standoff: float = 0.9
    max_retries: int = 0
    on_failure: str = "abort"


@dataclass(frozen=True)
class MissionSpec:
    name: str
    description: str
    scene: MissionScene
    goals: tuple[MissionGoal, ...]


def _finite_pair(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} 必须是 [x, y]")
    return float(value[0]), float(value[1])


def _finite_triple(value: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} 必须是 [x, y, z]")
    return float(value[0]), float(value[1]), float(value[2])


def _load_scene(value: Any) -> MissionScene:
    if not isinstance(value, dict):
        raise ValueError("mission.scene 必须是 mapping")
    instruction = value.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("mission.scene.instruction 不能为空")
    target_color = str(value.get("target_color", "")).strip().lower()
    if target_color not in SUPPORTED_COLORS:
        raise ValueError(f"mission.scene.target_color 必须是 {sorted(SUPPORTED_COLORS)}")

    raw_decoys = value.get("decoys", [])
    if not isinstance(raw_decoys, list):
        raise ValueError("mission.scene.decoys 必须是列表")
    decoys = []
    for index, decoy in enumerate(raw_decoys):
        if not isinstance(decoy, list) or len(decoy) != 3:
            raise ValueError(f"mission.scene.decoys[{index}] 必须是 [x, y, color]")
        color = str(decoy[2]).strip().lower()
        if color not in SUPPORTED_COLORS:
            raise ValueError(f"mission.scene.decoys[{index}] 颜色不受支持: {color}")
        if color == target_color:
            raise ValueError("目标颜色不能同时用于干扰物")
        decoys.append((float(decoy[0]), float(decoy[1]), color))

    return MissionScene(
        start=_finite_pair(value.get("start"), "mission.scene.start"),
        instruction=instruction.strip(),
        target_color=target_color,
        target=_finite_triple(value.get("target"), "mission.scene.target"),
        decoys=tuple(decoys),
    )


def _load_goals(value: Any) -> tuple[MissionGoal, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("mission.goals 必须是非空列表")
    goals = []
    goal_ids = set()
    tracked_target_count = 0
    for index, raw_goal in enumerate(value):
        if not isinstance(raw_goal, dict):
            raise ValueError(f"mission.goals[{index}] 必须是 mapping")
        goal_id = str(raw_goal.get("id", "")).strip()
        if not goal_id or goal_id in goal_ids:
            raise ValueError(f"mission.goals[{index}].id 缺失或重复: {goal_id!r}")
        goal_ids.add(goal_id)
        kind = str(raw_goal.get("kind", "")).strip().lower()
        if kind not in SUPPORTED_GOAL_KINDS:
            raise ValueError(f"mission.goals[{index}].kind 不受支持: {kind!r}")
        label = str(raw_goal.get("label", goal_id)).strip()
        if not label:
            raise ValueError(f"mission.goals[{index}].label 不能为空")

        raw_retries = raw_goal.get("max_retries", 0)
        if isinstance(raw_retries, bool) or not isinstance(raw_retries, int):
            raise ValueError(f"mission.goals[{index}].max_retries 必须是非负整数")
        if raw_retries < 0:
            raise ValueError(f"mission.goals[{index}].max_retries 必须是非负整数")
        on_failure = str(raw_goal.get("on_failure", "abort")).strip().lower()
        if on_failure not in SUPPORTED_FAILURE_ACTIONS:
            raise ValueError(
                f"mission.goals[{index}].on_failure 必须是 "
                f"{sorted(SUPPORTED_FAILURE_ACTIONS)}"
            )

        if kind == "pose":
            pose = _finite_pair(raw_goal.get("pose"), f"mission.goals[{index}].pose")
            goals.append(
                MissionGoal(
                    goal_id,
                    kind,
                    label,
                    pose=pose,
                    max_retries=raw_retries,
                    on_failure=on_failure,
                )
            )
        else:
            tracked_target_count += 1
            standoff = float(raw_goal.get("standoff", 0.9))
            if standoff <= 0.0:
                raise ValueError(f"mission.goals[{index}].standoff 必须大于 0")
            goals.append(
                MissionGoal(
                    goal_id,
                    kind,
                    label,
                    standoff=standoff,
                    max_retries=raw_retries,
                    on_failure=on_failure,
                )
            )

    if tracked_target_count != 1:
        raise ValueError("当前任务执行器要求恰好一个 tracked_target 目标")
    return tuple(goals)


def load_mission(path: str | Path) -> MissionSpec:
    """读取并校验固定多目标任务。"""
    mission_path = Path(path).expanduser().resolve()
    with mission_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("任务配置顶层必须是 mapping")
    if int(config.get("schema_version", 1)) != 1:
        raise ValueError("只支持 schema_version=1")
    name = str(config.get("name", "")).strip()
    if not name:
        raise ValueError("mission.name 不能为空")
    return MissionSpec(
        name=name,
        description=str(config.get("description", "")).strip(),
        scene=_load_scene(config.get("scene")),
        goals=_load_goals(config.get("goals")),
    )
