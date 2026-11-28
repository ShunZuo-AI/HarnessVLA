# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""dual_franka 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.real_world.dual_franka.planner_prompts import exploration_instructions as explore_parts
from environments.real_world.dual_franka.planner_prompts import robot_operating_rules as system_parts
from environments.real_world.dual_franka.planner_prompts import task_prompt_template as user_parts
from harnessvla.planner_prompts.format_prompt_sections import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """生成双臂 Franka 系统提示词。"""
    if (variables or {}).get("mode") == "explore":
        return explore_parts.system_prompt()
    node: dict[str, object] = {
        "ROLE": system_parts.ROLE,
        "RUNTIME": system_parts.RUNTIME,
        "SAFETY RULES": Numbered(system_parts.RULES),
        "CAMERA AND PROJECTION RULES": Numbered(system_parts.CAMERA_AND_PROJECTION),
        "VLA SEGMENT GATES": Numbered(system_parts.VLA_GATES),
        "WORKFLOW": Numbered(system_parts.WORKFLOW),
    }
    return node


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """生成当前任务的初始用户提示词。"""
    prompt_section: dict[str, object] = {
        "TASK": user_parts.TASK,
        "TASK CONSTRAINTS": user_parts.CONSTRAINTS,
        "BEGIN": explore_parts.BEGIN if (variables or {}).get("mode") == "explore" else user_parts.BEGIN,
    }
    if (variables or {}).get("mode") == "explore":
        prompt_section["EXPLORATION OUTPUT"] = "Use {{memory_inbox}} for reviewable exploration notes and {{output_dir}}/attempts/ for failed-attempt archives."
    return prompt_section
