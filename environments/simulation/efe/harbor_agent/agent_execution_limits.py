# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义 EFE 与 Harbor 适配器共用的常量及预算停止检查。"""

from harnessvla.planner.planner_interface import codex_sandbox_choices

# Codex sandbox modes. An EFE evaluation isolates the robot behind HarnessVLA tools;
# ``full-access`` lets the planner's shell reach the simulator directly.
sandbox_choices = codex_sandbox_choices

# 这些错误表示预算耗尽，Harbor 仍将回合交给评测器评分。
budget_stop_markers = ("sdk timed out after", "planner timed out after", "planner timeout expired")


def is_budget_stop(error: str | None) -> bool:
    """判断规划器错误是否表示时间预算耗尽。"""
    normalized_message = error.lower() if isinstance(error, str) else ""
    return any(marker in normalized_message for marker in budget_stop_markers)
