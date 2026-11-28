# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.real_world.franka.planner_prompts import robot_operating_rules as system_sections
from environments.real_world.franka.planner_prompts import task_prompt_template as user_parts
from harnessvla.planner_prompts.format_prompt_sections import Numbered, PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """生成 Franka 系统提示词。"""
    return {
        "ROLE": system_sections.ROLE,
        "RUNTIME": system_sections.RUNTIME,
        "SAFETY RULES": Numbered(system_sections.RULES),
        "WORKFLOW": Numbered(system_sections.WORKFLOW),
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """生成当前任务的初始用户提示词。"""
    return {"TASK": user_parts.TASK, "TASK CONSTRAINTS": user_parts.CONSTRAINTS, "BEGIN": user_parts.BEGIN}
