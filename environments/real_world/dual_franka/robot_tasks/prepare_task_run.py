# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""将任务选择和现场配置转换为本次运行参数。"""

from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
from environments.real_world.dual_franka.robot_connection_and_control.load_robot_settings import default_config
from environments.real_world.dual_franka.robot_tasks.dual_arm_task_descriptions import get_dual_franka_task
from environments.real_world.franka.robot_connection_and_control.load_robot_settings import set_robot_config_path, validate_calibration_sources
from harnessvla.action_models.am_runtime import select_am
from harnessvla.environment_runtime.robot_spec import RunConfig
from harnessvla.utils.project_paths_and_devices import get_memory_dir, get_repo_root


def task_recipe_tag(task_id: int) -> str:
    """保留冒烟测试标识，按名称区分分类任务。"""
    dual_franka_task = get_dual_franka_task(task_id)
    return "dual_franka_t0" if task_id == 0 else f"dual_franka_{dual_franka_task.name}"


def parse_run_config(args: argparse.Namespace) -> RunConfig:
    select_am(args, "dual_franka")
    set_robot_config_path(args.robot_config or default_config)
    validate_calibration_sources()
    if args.task_id is None:
        raise ValueError("--task-id is required")
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import prepare

    args._flash_options = prepare(args, "dual_franka")
    task = get_dual_franka_task(args.task_id)
    recipe_tag = task_recipe_tag(args.task_id)
    explore = args.explore
    timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
    output_dir = Path(args.output_dir or get_repo_root() / "logs" / f"{timestamp}_dual_franka_t{args.task_id}")
    memory_dir = Path(args.memory_dir).expanduser().resolve() if args.memory_dir else get_memory_dir("dual_franka")
    constraints = "\n".join(f"{index}. {constraint}" for index, constraint in enumerate(task.constraints, 1))
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=output_dir,
        prompt_vars={
            "task_id": args.task_id,
            "task_name": task.name,
            "instruction": task.instruction,
            "setup": task.setup,
            "success_criteria": task.success_criteria,
            "constraints": constraints,
            "recipe_tag": recipe_tag,
            "mode": "explore" if explore else "eval",
            "memory_profile": args.memory_profile,
            "memory_dir": str(memory_dir),
            "memory_inbox": str(memory_dir / "_internal" / "inbox" / recipe_tag),
            "session_number": 1,
            "session_max": max(1, args.explore_sessions) if explore else 1,
        },
        task_desc={"task_id": args.task_id, "task_name": task.name},
    )
