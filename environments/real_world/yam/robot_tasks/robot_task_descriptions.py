# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""注册 YAM 任务，约束探索和结果分类方式。"""

task_instructions = {
    0: "Inspect the current state, then exercise one small translation, one small wrist rotation, and the gripper controls for each arm in turn. Move only one arm per call. Keep translations at or below 0.02 metres and wrist rotations at or below 5 degrees per call. Use basic primitives only, without VLA actions. Stop if observations or feedback indicate unsafe motion. Finish only after the onsite operator confirms the result.",
    1: "Tidy up the table. Left and right refer to the top camera view. Sort all three bottles by brand. Place all Pepsi bottles in the bag on the left and all Coca-Cola bottles in the bag on the right. Move the bowls to uncover the spoons, place the white spoon in the white bowl and the pink spoon in the pink bowl, and return both bowls to their original marked positions: white bowl on the left and pink bowl on the right.",
    2: "Tidy up the table. Left and right refer to the top camera view. Sort all three bottles by brand. Place all Coca-Cola bottles in the bag on the left and all Pepsi bottles in the bag on the right. Move the bowls to uncover the spoons, place the white spoon in the white bowl and the pink spoon in the pink bowl, and return both bowls to their original marked positions: white bowl on the left and pink bowl on the right.",
}


def resolve_task_language(task_id: int, task_language: str | None = None) -> str:
    """为代理与环境服务解析相同任务指令。"""
    if type(task_id) is not int or task_id not in task_instructions:
        raise ValueError(f"unknown YAM task {task_id!r}; choices are 0, 1, 2")
    language = str(task_language).strip() if task_language else ""
    return language or task_instructions[task_id]


def classify_episode(status: dict) -> dict:
    """使用最新服务状态，不推断成功或清除停止状态。"""
    if status.get("eval_success") is True:
        termination_reason = "success"
    elif status.get("terminal_event") in {"failure", "abort"}:
        termination_reason = status["terminal_event"]
    elif status.get("stop_requested") is not False:
        termination_reason = "stopped"
    elif int(status.get("take_action_cnt", 0)) >= int(status.get("step_lim", 0)):
        termination_reason = "budget_exhausted"
    elif status.get("ready_for_motion") is not True or not status.get("episode_id"):
        termination_reason = "awaiting_ready"
    else:
        termination_reason = "ready"
    return {"reason": termination_reason, "can_continue": termination_reason == "ready", **status}
