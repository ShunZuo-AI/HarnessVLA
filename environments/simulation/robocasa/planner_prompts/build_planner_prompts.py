# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.simulation.robocasa.planner_prompts import evaluation_instructions as evaluate_parts
from environments.simulation.robocasa.planner_prompts import exploration_instructions as explore_parts
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> dict[str, PromptNode]:
    """返回 RoboCasa 系统提示词结构。"""
    if (variables or {}).get("mode", "eval") == "explore":
        return explore_parts.system_prompt()
    return evaluate_parts.system_prompt(variables)


def user_prompt(variables: Mapping[str, object] | None = None) -> dict[str, PromptNode]:
    """返回首条用户消息结构。"""
    run_mode = explore_parts.USER_MODE if (variables or {}).get("mode", "eval") == "explore" else evaluate_parts.USER_MODE
    return {
        "Task": """
        - task:    {{task_name}} / {{split}}
        - seed:    {{seed}}
        - output_dir: {{output_dir}}
        - output:  {{output_dir}}/
          - audit filename:  {{recipe_tag}}.json
        """,
        "Mode": run_mode,
    }
