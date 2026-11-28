# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.simulation.libero.planner_prompts import evaluation_instructions as evaluate_parts
from environments.simulation.libero.planner_prompts import exploration_instructions as explore_parts
from environments.simulation.libero.planner_prompts import task_prompt_template as user_parts
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """按运行模式生成 LIBERO 系统提示词。"""
    variables = variables or {}
    if variables.get("mode", "eval") == "explore" and variables.get("policy_kind") != "wam":
        return explore_parts.system_prompt(variables)
    return evaluate_parts.system_prompt(variables)


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """生成 LIBERO 用户提示词结构。"""
    variables = variables or {}
    if variables.get("policy_kind") == "wam":
        return {"CELL": user_parts.CELL, "MEMORY": user_parts.WAM_MEMORY, "BEGIN": user_parts.WAM_BEGIN}
    run_mode = user_parts.GEOMETRY_MODE if variables.get("geometry") else user_parts.MODE
    return {"CELL": user_parts.CELL, "MODE": run_mode, "BEGIN": user_parts.BEGIN}


__all__ = ["system_prompt", "user_prompt"]
