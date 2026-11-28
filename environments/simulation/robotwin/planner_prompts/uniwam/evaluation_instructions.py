# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""评测任务的系统提示词与控制规则。"""

from environments.simulation.robotwin.planner_prompts import evaluation_instructions as evaluation_prompt
from harnessvla.planner_prompts.format_prompt_sections import PromptNode

TRANSFER = (
    """Transfer roles, phase order, required arms, observable gates,
VLA/analytic division, terminal action, and known failures. Historical LingBot
chunk counts are not UniWAM timing: choose chunks from current progress.
"""
    + evaluation_prompt.TRANSFER_GEOMETRY
)

CONTROL = (
    """Omit prompt in wam_act to use the current task_language, or provide a
concrete subtask instruction for this call.
Each chunk contains 16 qpos actions; max_chunks defaults to 1. Execution history is
maintained automatically across VLA and analytic tools. """
    + evaluation_prompt.CONTROL_GUIDANCE
)


def system_prompt() -> PromptNode:
    """在公共评测提示词中加入 UniWAM 控制说明。"""
    return evaluation_prompt.system_prompt(transfer=TRANSFER, control=CONTROL)
