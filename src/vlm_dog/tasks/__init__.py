"""任务层：把自然语言任务拆成可执行导航目标。"""

from .destinations import (
    Destination,
    DestinationInstance,
    DestinationNotFoundError,
    DestinationRegistry,
    destination_waypoint,
    is_stop_command,
    nearest_instance_to,
    select_nearest_reachable_instance,
    load_destinations,
    normalize_command_text,
)
from .execution import (
    MissionRouteSelection,
    SkippedMissionGoal,
    plan_mission_goal_route,
    select_reachable_mission_goal,
)
from .mission import MissionGoal, MissionScene, MissionSpec, load_mission

__all__ = [
    "MissionGoal",
    "MissionScene",
    "MissionSpec",
    "MissionRouteSelection",
    "SkippedMissionGoal",
    "Destination",
    "DestinationInstance",
    "DestinationNotFoundError",
    "DestinationRegistry",
    "destination_waypoint",
    "is_stop_command",
    "nearest_instance_to",
    "select_nearest_reachable_instance",
    "load_destinations",
    "load_mission",
    "normalize_command_text",
    "plan_mission_goal_route",
    "select_reachable_mission_goal",
]
