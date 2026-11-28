# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

# you may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0

"""通过统一任务收尾钩子记录 YAM 真实任务结果。"""

from __future__ import annotations
from pathlib import Path
from harnessvla.evaluation import RunFinalizationContext, write_json_atomic


def finalize_run(context: RunFinalizationContext) -> Path:
    """区分规划器结束声明与操作员确认的环境成功。"""
    context.output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_status = "unknown" if context.environment_success is None else "success" if context.environment_success else "not_successful"
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            "robot": context.robot_name,
            "task": dict(context.task_desc),
            "environment_success": context.environment_success,
            "status": evaluation_status,
            "success_source": "environment_eval_success",
            "planner_finish_request": dict(context.finish_result or {}),
            "agent_error": context.agent_error,
            "elapsed_s": context.elapsed_s,
            "planner": context.planner,
            "model": context.model,
            "stats": dict(context.stats),
        },
    )
