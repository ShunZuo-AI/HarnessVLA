# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""选择评测或探索提示词，并按所选动作模型填充工具说明。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.simulation.robodojo.planner_prompts import evaluation_instructions as evaluate_parts
from environments.simulation.robodojo.planner_prompts import exploration_instructions as explore_parts
from environments.simulation.robodojo.planner_prompts import task_prompt_template as user_parts
from environments.simulation.robodojo.planner_prompts.policy_instructions import policy_prompts
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """选择 RoboDojo 评测或探索系统提示词。"""
    if (variables or {}).get("mode") == "explore":
        return explore_parts.system_prompt(variables)
    return evaluate_parts.system_prompt(variables)


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    policy_backend = (variables or {}).get("vla_backend") or "vpp2"
    prompt_sections = {"TASK": user_parts.TASK.replace("{{policy_control}}", policy_prompts[policy_backend]["policy_control"]), "BEGIN": user_parts.BEGIN}
    if (variables or {}).get("mode") == "eval-fair":
        return {"TASK": "{{task}} / layout {{layout}}"}
    return prompt_sections


__all__ = ["system_prompt", "user_prompt"]
