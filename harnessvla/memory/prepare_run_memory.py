# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""任务启动前为命令行和 Dashboard 准备经验库。"""

from __future__ import annotations
from argparse import Namespace
from harnessvla.environment_runtime.robot_spec import RobotSpec, RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.memory.download_robot_memory import cache_robot_memory_dataset
from harnessvla.planner.planner_interface import resolve_model
from harnessvla.utils.project_paths_and_devices import get_memory_dir


def prepare_run_memory(args: Namespace, spec: RobotSpec, config: RunConfig) -> None:
    """为提示词、工具和回放设置统一记忆根目录。"""
    # Pin the same resolved Codex environment model for selection and planner.
    args.model = resolve_model(args.planner, args.model)
    if spec.prepare_memory is not None:
        spec.prepare_memory(args, config)
        return
    memory_profile = getattr(args, "memory_profile", None) or ("local" if getattr(args, "explore", False) else "hf")
    if memory_profile == "local":
        return
    if args.memory_repo is not None:
        memory_root = cache_robot_memory_dataset(args.memory_repo, spec.name)
        config.prompt_vars["memory_dir"] = str(memory_root)
        args.memory_dir = str(memory_root)
        return
    MemoryManager(get_memory_dir(spec.name)).sync(remote_repo=spec.memory_repo_id)
