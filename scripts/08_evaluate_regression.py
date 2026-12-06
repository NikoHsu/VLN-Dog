#!/usr/bin/env python3
"""阶段 8: 从固定场景清单和 metrics 文件执行离线导航回归验收。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = PROJECT_ROOT / "config/regression_scenarios.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "output/stage7/regression_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="离线评测阶段 7 固定场景回归结果")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _finite_number(value: Any, label: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{label} 缺失或不是数字: {value!r}")
        return None
    number = float(value)
    if not math.isfinite(number):
        errors.append(f"{label} 不是有限数字: {value!r}")
        return None
    return number


def _xy_distance(left: Iterable[float], right: Iterable[float]) -> float:
    left_xy = [float(value) for value in list(left)[:2]]
    right_xy = [float(value) for value in list(right)[:2]]
    return math.hypot(left_xy[0] - right_xy[0], left_xy[1] - right_xy[1])


def _decoy_signatures(entries: Any) -> list[tuple[float, float, str]] | None:
    if not isinstance(entries, list):
        return None
    signatures = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        position = entry.get("position")
        color = entry.get("color")
        if not isinstance(position, list) or len(position) < 2 or not isinstance(color, str):
            return None
        signatures.append((float(position[0]), float(position[1]), color.lower()))
    return signatures


def _decoys_match(
    actual: Any,
    expected: Any,
    tolerance_m: float,
) -> bool:
    actual_signatures = _decoy_signatures(actual)
    expected_signatures = _decoy_signatures(expected)
    if actual_signatures is None or expected_signatures is None:
        return False
    if len(actual_signatures) != len(expected_signatures):
        return False

    unmatched = list(actual_signatures)
    for expected_decoy in expected_signatures:
        match_index = None
        for index, actual_decoy in enumerate(unmatched):
            color_match = actual_decoy[2] == expected_decoy[2]
            distance = math.hypot(
                actual_decoy[0] - expected_decoy[0],
                actual_decoy[1] - expected_decoy[1],
            )
            if color_match and distance <= tolerance_m:
                match_index = index
                break
        if match_index is None:
            return False
        unmatched.pop(match_index)
    return True


def evaluate_scenario(
    scenario: dict[str, Any],
    thresholds: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    name = str(scenario.get("name", "<unnamed>"))
    result: dict[str, Any] = {
        "name": name,
        "passed": False,
        "status": "failed",
        "metrics": None,
        "checks": {},
        "errors": [],
    }

    metrics_value = scenario.get("metrics")
    if not isinstance(metrics_value, str) or not metrics_value.strip():
        result["errors"].append("场景未配置 metrics 路径")
        return result
    metrics_path = Path(metrics_value)
    if not metrics_path.is_absolute():
        metrics_path = project_root / metrics_path
    result["metrics"] = str(metrics_path)
    if not metrics_path.is_file():
        result["errors"].append(f"找不到 metrics 文件: {metrics_path}")
        return result

    try:
        with metrics_path.open(encoding="utf-8") as file:
            metrics = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        result["errors"].append(f"读取 metrics 失败: {error}")
        return result
    if not isinstance(metrics, dict):
        result["errors"].append("metrics 顶层不是 JSON object")
        return result

    checks: dict[str, dict[str, Any]] = result["checks"]

    def add_check(check_name: str, passed: bool, actual: Any, expected: Any) -> None:
        checks[check_name] = {
            "passed": bool(passed),
            "actual": actual,
            "expected": expected,
        }
        if not passed:
            result["errors"].append(f"{check_name}: actual={actual!r}, expected={expected!r}")

    success = metrics.get("success") is True
    add_check("success", success, metrics.get("success"), True)

    target_color = str(scenario.get("target_color", "")).lower()
    actual_color = str(metrics.get("target_color", "")).lower()
    add_check("target_color", actual_color == target_color, actual_color, target_color)

    expected_truth = scenario.get("target_truth")
    actual_truth = metrics.get("target_world_truth")
    truth_tolerance = float(thresholds.get("truth_xy_tolerance_m", 0.001))
    truth_matches = False
    truth_distance = None
    truth_shapes_match = (
        isinstance(expected_truth, list)
        and len(expected_truth) >= 2
        and isinstance(actual_truth, list)
    )
    if truth_shapes_match:
        try:
            truth_distance = _xy_distance(actual_truth, expected_truth)
            truth_matches = truth_distance <= truth_tolerance
        except (TypeError, ValueError):
            truth_matches = False
    add_check(
        "scene_truth",
        truth_matches,
        {
            "actual": actual_truth,
            "distance_m": truth_distance,
        },
        {
            "expected": expected_truth,
            "tolerance_m": truth_tolerance,
        },
    )

    decoy_tolerance = float(thresholds.get("decoy_xy_tolerance_m", 0.01))
    decoys_match = _decoys_match(
        metrics.get("decoys", []),
        scenario.get("decoys", []),
        decoy_tolerance,
    )
    add_check(
        "decoys",
        decoys_match,
        metrics.get("decoys", []),
        {
            "expected": scenario.get("decoys", []),
            "tolerance_m": decoy_tolerance,
        },
    )

    localization_limit = float(thresholds["localization_error_m_max"])
    localization_error = _finite_number(
        metrics.get("localization_error_m"), "localization_error_m", result["errors"]
    )
    localization_passed = (
        localization_error is not None and localization_error <= localization_limit
    )
    add_check(
        "localization_error",
        localization_passed,
        localization_error,
        {"max_m": localization_limit},
    )

    goal_limit = float(thresholds["final_goal_distance_m_max"])
    goal_error = _finite_number(
        metrics.get("final_goal_distance_m"), "final_goal_distance_m", result["errors"]
    )
    goal_passed = goal_error is not None and goal_error <= goal_limit
    add_check("final_goal_distance", goal_passed, goal_error, {"max_m": goal_limit})

    collision_limit = int(thresholds["max_collision_steps"])
    collision_steps = metrics.get("raw_grid_collision_steps")
    collision_passed = (
        isinstance(collision_steps, int)
        and not isinstance(collision_steps, bool)
        and collision_steps <= collision_limit
    )
    add_check(
        "raw_grid_collisions",
        collision_passed,
        collision_steps,
        {"max_steps": collision_limit},
    )

    upright_limit = float(thresholds["min_upright"])
    upright = _finite_number(metrics.get("min_upright"), "min_upright", result["errors"])
    upright_passed = upright is not None and upright >= upright_limit
    add_check("min_upright", upright_passed, upright, {"min": upright_limit})

    expected_source = thresholds.get("expected_bbox_source")
    if expected_source is not None:
        actual_source = metrics.get("bbox_source")
        source_passed = actual_source == expected_source
        add_check("bbox_source", source_passed, actual_source, expected_source)

    # 重复添加的数值解析错误去重，保持输出稳定。
    result["errors"] = list(dict.fromkeys(result["errors"]))
    result["passed"] = not result["errors"]
    result["status"] = "passed" if result["passed"] else "failed"
    return result


def evaluate_config(
    config: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    thresholds = config.get("thresholds")
    scenarios = config.get("scenarios")
    if not isinstance(thresholds, dict):
        raise ValueError("配置缺少 thresholds")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("配置缺少非空 scenarios")

    results = [
        evaluate_scenario(scenario, thresholds, project_root)
        for scenario in scenarios
        if isinstance(scenario, dict)
    ]
    if len(results) != len(scenarios):
        invalid_count = len(scenarios) - len(results)
        raise ValueError(f"有 {invalid_count} 个场景不是 object")
    passed_count = sum(result["passed"] for result in results)
    return {
        "schema_version": int(config.get("schema_version", 1)),
        "passed": passed_count == len(results),
        "passed_count": passed_count,
        "total_count": len(results),
        "thresholds": thresholds,
        "results": results,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print("=" * 96)
    print(
        "阶段 7 回归: "
        f"{summary['passed_count']}/{summary['total_count']} 通过"
    )
    print("=" * 96)
    print(
        f"{'场景':<28} {'结果':<8} {'定位(m)':>9} "
        f"{'终点(m)':>9} {'碰撞':>7} {'直立度':>9}"
    )
    for result in summary["results"]:
        checks = result["checks"]
        localization = checks.get("localization_error", {}).get("actual")
        goal = checks.get("final_goal_distance", {}).get("actual")
        collisions = checks.get("raw_grid_collisions", {}).get("actual")
        upright = checks.get("min_upright", {}).get("actual")

        def format_number(value: Any, digits: int = 3) -> str:
            return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"

        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"{result['name']:<28} {status:<8} {format_number(localization):>9} "
            f"{format_number(goal):>9} {str(collisions):>7} {format_number(upright):>9}"
        )
        if not result["passed"]:
            for error in result["errors"]:
                print(f"  - {error}")


def main() -> int:
    args = parse_args()
    config_path = args.scenarios.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    try:
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError("场景配置顶层不是 mapping")
        summary = evaluate_config(config, project_root)
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 2

    summary["scenario_config"] = str(config_path)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print_summary(summary)
    print(f"[输出] {output_path}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
