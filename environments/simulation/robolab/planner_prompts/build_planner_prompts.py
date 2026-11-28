# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robolab 接入，组装此机器人的系统提示词和单次任务用户提示词。"""

from __future__ import annotations
from collections.abc import Mapping
from harnessvla.planner_prompts.format_prompt_sections import PromptNode


def system_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """描述已注册的控制和观测工具。"""
    policy_available = (variables or {}).get("policy_backend", "pi05") == "pi05"
    return {
        "ROLE": "Control one RoboLab DROID simulation episode using the registered HarnessVLA tools. Follow the current task language and preserve completed subgoals.",
        "OBSERVE": "Start with view_env_state(step=0). Inspect the current external and wrist camera images before acting. Recheck them after each action; policy motion alone does not establish task success.",
        "CONTROL": (
            "Use pi05_act for a short policy chunk, or execute_action for one native 8-value DROID joint-position action. "
            if policy_available
            else "Use execute_action for one native 8-value DROID joint-position action. "
        )
        + "The environment reports success and step-limit termination. Stop acting once the episode ends.",
        "RESULT": "Use the latest view_env_state status to decide whether the benchmark task succeeded. Report uncertainty if the environment has not returned a terminal result.",
    }


def user_prompt(variables: Mapping[str, object] | None = None) -> PromptNode:
    """提供所选基准任务和随机种子。"""
    del variables
    return {
        "TASK": "RoboLab task: {{task}}; seed: {{seed}}.",
        "BEGIN": "Call view_env_state(step=0), read the task language, then choose the first short action.",
    }
