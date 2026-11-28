# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析 UniWAM 资源、环境和参数，生成模型工作进程的启动配置。"""

import argparse
import json
from pathlib import Path
from harnessvla.robots.components.uniwam import HISTORY_LENGTH, action_chunk_size
from harnessvla.robots.components.uniwam import USES_SESSIONS as USES_SESSIONS
from harnessvla.robots.components.uniwam.adapter import ADAPTERS as ADAPTERS

OPTION_FIELDS = ()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """为 UniWAM 注册通用权重和 Python 选项。"""


def validate_options(args: argparse.Namespace) -> None:
    """启动前检查完整策略代码和权重资源。"""
    model_root = Path(args.am_checkpoint).expanduser().resolve()
    for name in ("policy", "checkpoint/pytorch_model", "wan", "vlm"):
        if not (model_root / name).is_dir():
            raise ValueError(f"UniWAM resource directory not found: {model_root / name}")
    for name in ("policy/deploy_policy.py", "checkpoint/config.json"):
        if not (model_root / name).is_file():
            raise ValueError(f"UniWAM resource file not found: {model_root / name}")
    config = json.loads((model_root / "checkpoint/config.json").read_text())
    if config.get("common", {}).get("action_chunk_size") != action_chunk_size:
        raise ValueError(f"UniWAM checkpoint requires action_chunk_size={action_chunk_size}")
    flow = config.get("flow_source", {})
    if flow.get("mode") != "history" or flow.get("history_length") != HISTORY_LENGTH:
        raise ValueError(f"UniWAM checkpoint requires flow_source.mode=history and history_length={HISTORY_LENGTH}")
    args.am_checkpoint = str(model_root)


def worker_arguments(args: argparse.Namespace) -> list[str]:
    """相对权重资源目录解析模型依赖。"""
    return []
