# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义并严格校验带版本的冻结计划数据格式。"""

import math
import re
from jsonschema import validate
from environments.simulation.robodojo.planner_tools import arm_actions_and_observations as tools
from environments.simulation.robodojo.recorded_task_replay.locate_mask_target import anchor_method
from harnessvla.tools import iter_tools

ACTIONS = {"move_to", "set_gripper", "pi0_pick"}

# 仅保留旧版计划的数据格式，不恢复已删除的动作实现或启用 Flash。
legacy_action_schemas = {
    "move_to": {
        "type": "object",
        "properties": {
            "xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "arm": {"type": "string", "enum": ["left", "right"]},
            "gripper": {"type": "number"},
        },
        "required": ["xyz"],
    },
    "set_gripper": {
        "type": "object",
        "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "gripper": {"type": "number"}},
        "required": ["arm", "gripper"],
    },
}


def task_name(value: str) -> str:
    """校验由任务生成的记忆文件名。"""
    if not re.fullmatch(r"[a-zA-Z0-9_]+", value):
        raise ValueError("Invalid Flash task name")
    return value


def vector(value) -> list[float]:
    """校验有限三维向量。"""
    if not isinstance(value, list) or len(value) != 3 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        raise ValueError("Expected finite xyz vector")
    return [float(v) for v in value]


def validate_plan(plan: dict) -> dict:
    """执行运动前拒绝未知字段和动作。"""
    if set(plan) != {"version", "task", "anchors", "actions"} or plan["version"] != 2:
        raise ValueError("Unsupported Flash plan")
    task_name(plan["task"])
    anchors = plan["anchors"]
    if not isinstance(anchors, dict) or not anchors:
        raise ValueError("Flash plan requires anchors")
    for anchor in anchors.values():
        if (
            set(anchor) != {"query", "method", "refine_camera", "min_score"}
            or anchor["method"] != anchor_method
            or not isinstance(anchor["query"], str)
            or not anchor["query"].strip()
        ):
            raise ValueError("Invalid symbolic anchor")
        if not isinstance(anchor["min_score"], (int, float)) or not 0 <= anchor["min_score"] <= 1:
            raise ValueError("Invalid segmentation threshold")
        if anchor["refine_camera"] not in (None, "cam_left_wrist", "cam_right_wrist"):
            raise ValueError("Invalid refinement camera")
    if not isinstance(plan["actions"], list) or not 1 <= len(plan["actions"]) <= 200:
        raise ValueError("Plan must contain 1..200 actions")
    specifications = {tool.name: tool.input_schema for tool in iter_tools(tools)}
    specifications.update(legacy_action_schemas)
    for entry in plan["actions"]:
        if set(entry) != {"action", "arguments", "anchor", "offset"} or entry["action"] not in ACTIONS:
            raise ValueError("Unsupported Flash action")
        if entry["anchor"] not in anchors:
            raise ValueError("Unknown anchor")
        args = dict(entry["arguments"])
        if entry["action"] == "move_to":
            if "xyz" in args:
                raise ValueError("Frozen moves must use relative offsets")
            args["xyz"] = vector(entry["offset"])
        elif entry["offset"] is not None:
            raise ValueError("Only move_to has an offset")
        validate(args, {**specifications[entry["action"]], "additionalProperties": False})
        if "gripper" in args and args["gripper"] not in (-1, 0, 1):
            raise ValueError("Invalid gripper command")
        for key, value in args.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite argument")
            if key in {"max_steps", "max_chunks"} and not 1 <= value <= 200:
                raise ValueError("Invalid action budget")
    return plan
