# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""使用已保存计划进行 Flash 回放。"""

from __future__ import annotations
import time
from harnessvla.environment_runtime.discover_robot_environments import get_robot_spec
from harnessvla.planner.planner_interface import Planner, PlannerResult
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.run_logging import get_logger

logger = get_logger("flash")


class FlashPlanner(Planner):
    """使用运行时工具集回放已记录的程序。"""

    def __init__(self, *, recipe_tag: str, robot_name: str) -> None:
        """记录回放任务标识，由机器人解析对应程序。"""
        self._recipe_tag = recipe_tag
        self._robot_name = robot_name

    def solve(self, *, system_prompt: str, user_message: str, toolkit: Toolkit, max_turns: int, input_queue=None, dashboard_interaction=None) -> PlannerResult:
        """回放指定任务程序，不使用提示词和轮次预算。"""
        run_flash = get_robot_spec(self._robot_name).run_flash
        if run_flash is None:
            return PlannerResult(error=f"the {self._robot_name} robot records no Flash plans, so --planner flash has nothing to replay")

        started_at = time.time()
        try:
            outcome = run_flash(toolkit, self._recipe_tag, logger.info)
        except Exception as exception:
            return PlannerResult(error=f"{type(exception).__name__}: {exception}")
        elapsed_seconds = time.time() - started_at

        solved = bool(outcome.get("done"))
        return PlannerResult(
            finish_result={
                "status": "success" if solved else "failure",
                "summary": (
                    f"replayed the {outcome.get('program', self._recipe_tag)} program: "
                    f"{outcome.get('plan')} actions, "
                    f"{outcome.get('anchors')} anchors re-localized"
                ),
            },
            stats={
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "turns_used": 0,
                "tool_calls": outcome.get("plan", 0),
                "elapsed_s": round(elapsed_seconds, 1),
            },
        )
