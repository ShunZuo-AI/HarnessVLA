# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证各机器人工具名称、说明和参数 schema。"""

from __future__ import annotations
import json
from pathlib import Path
import pytest
from environments.real_world.dual_franka.planner_tools.planner_tool_registration import DualFrankaToolkit
from environments.real_world.franka.planner_tools import arm_actions_and_observations as franka_tools
from environments.real_world.franka.robot_observations import camera_pixels_to_robot_coordinates as franka_perception
from environments.real_world.yam.planner_tools import arm_actions_and_observations as yam_tools
from environments.real_world.yam.planner_tools.planner_tool_registration import YamToolkit
from environments.simulation.libero.planner_tools import arm_actions_and_observations as libero_tools
from environments.simulation.libero.planner_tools.planner_tool_registration import LiberoToolkit
from environments.simulation.robocasa.planner_tools import arm_actions_and_observations as robocasa_tools
from environments.simulation.robocasa.planner_tools.robot_action_primitives import RoboCasaPrimitives
from environments.simulation.robodojo.planner_tools import arm_actions_and_observations as robodojo_tools
from environments.simulation.robodojo.planner_tools.planner_tool_registration import RoboDojoToolkit
from environments.simulation.robodojo.planner_tools.robot_action_primitives import RoboDojoPrimitives
from environments.simulation.robotwin.planner_tools import arm_actions_and_observations as robotwin_tools
from environments.simulation.robotwin.planner_tools.planner_tool_registration import RoboTwinToolkit
from environments.simulation.robotwin.planner_tools.robot_action_primitives import RoboTwinPrimitives
from harnessvla.environment_runtime.discover_robot_environments import environment_modules
from harnessvla.tools import iter_tools
from harnessvla.tools.shared_planner_tools import CommonTools

tool_declarations = {
    "common": list(iter_tools(CommonTools)),
    "franka": list(iter_tools(franka_tools.FrankaPrimitives, franka_tools, franka_perception)),
    "dual_franka": DualFrankaToolkit.declared_tools(),
    "yam": list(iter_tools(YamToolkit, yam_tools)),
    "libero": list(iter_tools(libero_tools, libero_tools.LiberoPrimitives, LiberoToolkit)),
    "robocasa": list(iter_tools(robocasa_tools, RoboCasaPrimitives)),
    "robodojo": list(iter_tools(robodojo_tools, RoboDojoPrimitives, RoboDojoToolkit)),
    "robotwin": list(iter_tools(robotwin_tools, RoboTwinPrimitives, RoboTwinToolkit)),
}


@pytest.mark.parametrize("group", sorted(tool_declarations))
def test_tool_declarations_match_pre_refactor_contracts(group: str) -> None:
    """对照固定工具声明快照验证接口。"""
    schema_baseline = json.loads((Path(__file__).parent / "fixtures" / "tool_schemas.json").read_text())
    path = (
        "harnessvla/tools/shared_planner_tools.py"
        if group == "common"
        else environment_modules()[group].replace(".", "/") + "/planner_tools/arm_actions_and_observations.py"
    )
    if group in {"franka", "dual_franka", "yam"}:
        path = f"environments/real_world/{group}/planner_tools/arm_actions_and_observations.py"
    expected = {item["name"]: item for item in schema_baseline["tools"][path]}
    if group == "robodojo":
        # Full-pose motion and saved-frame queries intentionally replace the
        # older tool API; keep a separate fixed snapshot of the new contract.
        expected = json.loads((Path(__file__).parent / "fixtures" / "robodojo_tool_schemas.json").read_text())
    if group == "libero":
        # The yaw fix deliberately extends the native declaration while all
        # other pre-refactor contracts remain unchanged.
        move = expected["move_to"]
        move["description"] = move["description"].replace(
            "Holds orientation (use rotate_wrist / rotate_pitch / move_pose to reorient).",
            "Holds orientation unless target_yaw is supplied; then both position and yaw must converge. Use rotate_pitch or move_pose for pitch changes.",
        )
        move["input_schema"]["properties"]["yaw_tol"] = {"type": "number", "description": "Positive finite yaw tolerance, rad (default 0.02)"}
    declarations = tool_declarations[group]
    actual = {item.name: {"name": item.name, "description": item.description, "input_schema": item.input_schema} for item in declarations}
    assert len(actual) == len(declarations)
    added = {"wam_act"} if group in {"libero", "robotwin"} else set()
    assert actual.keys() == expected.keys() | added
    for name in expected:
        assert actual[name] == expected[name], f"{group}/{name}"


@pytest.mark.parametrize("robot_name", sorted(tool_declarations))
def test_robot_tool_schemas_have_valid_object_inputs(robot_name: str) -> None:
    for spec in tool_declarations[robot_name]:
        assert isinstance(spec.description, str) and spec.description.strip()

        input_schema = spec.input_schema
        assert input_schema["type"] == "object"
        properties = input_schema.get("properties", {})
        required = input_schema.get("required", [])
        assert isinstance(properties, dict)
        assert len(required) == len(set(required))
        assert set(required) <= set(properties)


def test_robot_action_schemas_keep_bounded_vector_shapes() -> None:
    for robot in ("libero", "robodojo", "robotwin"):
        spec = next(item for item in tool_declarations[robot] if item.name == "move_to")
        xyz = spec.input_schema["properties"]["xyz"]
        assert xyz["type"] == "array"
        assert xyz["minItems"] == xyz["maxItems"] == 3


def test_robotwin_perception_schemas_use_the_same_view_coordinate_space() -> None:
    by_name = {spec.name: spec for spec in tool_declarations["robotwin"]}

    for tool_name, coordinate_name in (("sample_world_xyz", "pixels"), ("query_world_map", "bbox")):
        schema = by_name[tool_name].input_schema
        assert schema["required"] == ["view", coordinate_name]
        assert schema["properties"]["view"]["type"] == "string"
