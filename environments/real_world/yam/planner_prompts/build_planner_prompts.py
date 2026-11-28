# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""yam 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from environments.real_world.yam.planner_prompts import robot_operating_rules as system_parts
from environments.real_world.yam.planner_prompts import task_prompt_template as user_parts
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    policy_guidance = system_parts.VLA if (variables or {}).get("vla_enabled", False) else system_parts.PRIMITIVES_ONLY
    return {
        "ROLE": system_parts.ROLE,
        "READ ORDER": system_parts.READ_ORDER,
        **({"REAL-ROBOT EXPLORE": system_parts.EXPLORE} if (variables or {}).get("mode", "eval") == "explore" else {}),
        "RUNTIME": system_parts.RUNTIME,
        "PERCEPTION": system_parts.PERCEPTION,
        "CONTROL": system_parts.CONTROL,
        "POLICY AVAILABILITY": policy_guidance,
        "SUCCESS": system_parts.SUCCESS,
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    return {"CELL": user_parts.CELL, "BEGIN": user_parts.BEGIN}


__all__ = ["system_prompt", "user_prompt"]
