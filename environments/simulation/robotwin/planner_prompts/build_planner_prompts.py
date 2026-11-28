# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.simulation.robotwin.planner_prompts import evaluation_instructions as evaluate_parts
from environments.simulation.robotwin.planner_prompts import exploration_instructions as explore_parts
from environments.simulation.robotwin.planner_prompts import task_prompt_template as user_parts
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """按运行模式返回 RoboTwin 系统提示词。"""
    variables = variables or {}
    exploring = variables.get("mode") == "explore"
    if variables.get("policy_backend") == "uniwam":
        from environments.simulation.robotwin.planner_prompts.uniwam import evaluation_instructions as evaluate

        return explore_parts.system_prompt(transfer=evaluate.TRANSFER, control=evaluate.CONTROL) if exploring else evaluate.system_prompt()

    if exploring and variables.get("policy_kind") != "wam":
        return explore_parts.system_prompt()
    return evaluate_parts.system_prompt(variables)


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    variables = variables or {}
    is_uniwam = variables.get("policy_backend") == "uniwam"
    if variables.get("policy_kind") == "wam" and not is_uniwam:
        return {"TASK": user_parts.WAM_TASK, "MEMORY": user_parts.WAM_MEMORY}
    checkpoint = "UniWAM RoboTwin history-flow" if is_uniwam else "RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500"
    prompt = {"CELL": user_parts.CELL + f"- checkpoint: {checkpoint}\n", "BEGIN": user_parts.BEGIN}
    if variables.get("mode", "eval") == "explore":
        prompt["EXPLORE MODE"] = explore_parts.USER_MODE
    return prompt


__all__ = ["system_prompt", "user_prompt"]
