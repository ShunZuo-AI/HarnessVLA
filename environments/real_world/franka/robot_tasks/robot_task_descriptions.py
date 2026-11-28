# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""定义单 Franka 任务及其运行配置。"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class FrankaTask:
    """描述规划器接收的真实机器人任务。"""

    name: str
    instruction: str
    success_criteria: str
    constraints: tuple[str, ...]
    setup: str = ""
    vla_instruction: str | None = None


franka_tasks = {
    0: FrankaTask(
        name="primitive_smoke_test",
        instruction=("Inspect the current state, then exercise one conservative translation, one conservative rotation, and the gripper controls."),
        success_criteria=("Every requested primitive returns a usable result and the synchronized camera/state snapshots agree with the commanded change."),
        constraints=(
            "Keep translation commands at or below 0.02 m per call.",
            "Keep rotation commands at or below 0.15 rad per call.",
            "Stop immediately if images or state indicate unsafe motion.",
        ),
    ),
    1: FrankaTask(
        name="vla_grasp",
        instruction=(
            "Use bounded analytic motion to stage near the named object, ensure the gripper is open, then use vla_grasp for the contact-rich grasp attempt."
        ),
        success_criteria=("The target object visibly follows the gripper upward and remains stable between the fingers in both camera views."),
        constraints=(
            "Inspect both wrist and external camera views after every action.",
            "Use VLA only after a safe near-object staging pose is reached.",
            "Do not infer success from gripper position alone.",
        ),
    ),
}


def get_franka_task(task_id: int) -> FrankaTask:
    """按任务编号读取单臂配置。"""
    return lookup_franka_task(franka_tasks, task_id, "Franka")


def lookup_franka_task(tasks: dict[int, FrankaTask], task_id: int, robot: str) -> FrankaTask:
    """单臂和双臂各有任务表，错误消息列出所选机器人支持的编号。"""
    try:
        return tasks[int(task_id)]
    except (KeyError, ValueError) as exception:
        raise ValueError(f"unknown {robot} task {task_id!r}; choices are {sorted(tasks)}") from exception
