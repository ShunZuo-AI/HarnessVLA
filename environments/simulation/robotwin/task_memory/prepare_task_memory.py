# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，选择、下载或组织该机器人的任务与通用经验库。"""

import os
from argparse import Namespace
from harnessvla.environment_runtime.robot_spec import RunConfig
from harnessvla.memory import MemoryManager
from harnessvla.memory.download_robot_memory import cache_robot_memory_dataset
from harnessvla.memory.select_memory_version import validate_options
from harnessvla.utils.project_paths_and_devices import get_memory_dir


def prepare_memory(args: Namespace, config: RunConfig) -> None:
    """为 CLI 和 Dashboard 绑定同一记忆库。"""
    validate_options(args)
    memory_profile = getattr(args, "memory_profile", None) or ("local" if getattr(args, "explore", False) else "hf")
    if memory_profile == "local":
        return
    version = getattr(args, "memory_version", "auto")
    source = getattr(args, "memory_repo", None)
    if version == "auto" and source is None:
        memory_root = MemoryManager(get_memory_dir("robotwin")).sync(remote_repo="RLinf/RPent-memory")
    else:
        source = source or os.environ.get("HARNESSVLA_MEMORY_HF_REPO", "RLinf/RPent-memory")
        memory_root = cache_robot_memory_dataset(source, "robotwin", version=None if version == "auto" else version)
    config.prompt_vars.update(memory_dir=str(memory_root), memory_version=version)
    args.memory_dir = str(memory_root)
