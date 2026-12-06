"""多目标任务的路由选择与跳段策略。"""

from dataclasses import dataclass
from typing import Any, Tuple

from vlm_dog.perception.localization import standoff_point

from .mission import MissionGoal, MissionSpec


@dataclass(frozen=True)
class SkippedMissionGoal:
    """因无法规划路径而被跳过的任务目标。"""

    goal_index: int
    goal: MissionGoal
    reason: str


@dataclass(frozen=True)
class MissionRouteSelection:
    """从当前位置选择下一段可执行任务路线的结果。"""

    goal_index: int | None
    goal: MissionGoal | None
    waypoint: Tuple[float, float] | None
    path: list | None
    skipped_goals: tuple[SkippedMissionGoal, ...] = ()
    failure_reason: str | None = None


def plan_mission_goal_route(
    planner,
    grid: Any,
    robot_xy: Tuple[float, float],
    mission_goal: MissionGoal,
    tracked_target_xy,
    default_standoff: float,
    safety_dilation: int,
):
    """为 pose 或 tracked_target 任务目标规划当前段路线。"""
    if mission_goal.kind == "pose":
        candidate_goals = [mission_goal.pose]
    else:
        if tracked_target_xy is None:
            return None, None
        candidate_goals = [
            standoff_point(tracked_target_xy, robot_xy, standoff)
            for standoff in (
                mission_goal.standoff,
                mission_goal.standoff + 0.3,
                mission_goal.standoff + 0.6,
                default_standoff + 1.0,
            )
        ]

    for candidate_goal in candidate_goals:
        candidate_path = planner.plan(
            grid,
            robot_xy,
            candidate_goal,
            safety_dilation=safety_dilation,
        )
        if candidate_path:
            return candidate_goal, candidate_path
    return None, None


def select_reachable_mission_goal(
    planner,
    grid: Any,
    robot_xy: Tuple[float, float],
    mission: MissionSpec,
    tracked_target_xy,
    default_standoff: float,
    safety_dilation: int,
    start_index: int = 0,
) -> MissionRouteSelection:
    """选择下一段可执行目标，并按每个目标的策略跳过不可达目标。"""
    if not 0 <= start_index < len(mission.goals):
        raise ValueError(f"start_index 超出任务范围: {start_index}")

    skipped = []
    for index in range(start_index, len(mission.goals)):
        mission_goal = mission.goals[index]
        waypoint, path = plan_mission_goal_route(
            planner,
            grid,
            robot_xy,
            mission_goal,
            tracked_target_xy,
            default_standoff,
            safety_dilation,
        )
        if waypoint is not None and path is not None:
            return MissionRouteSelection(
                goal_index=index,
                goal=mission_goal,
                waypoint=waypoint,
                path=path,
                skipped_goals=tuple(skipped),
            )

        reason = f"任务目标 {mission_goal.label} 无法从当前位置规划路径"
        if mission_goal.on_failure != "skip":
            return MissionRouteSelection(
                goal_index=None,
                goal=mission_goal,
                waypoint=None,
                path=None,
                skipped_goals=tuple(skipped),
                failure_reason=reason,
            )
        skipped.append(SkippedMissionGoal(index, mission_goal, reason))

    return MissionRouteSelection(
        goal_index=None,
        goal=None,
        waypoint=None,
        path=None,
        skipped_goals=tuple(skipped),
        failure_reason="所有剩余任务目标均无法从当前位置规划路径",
    )
