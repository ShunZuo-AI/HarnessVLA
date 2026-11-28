# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析 Fast-WAM 资源、环境和参数，生成模型工作进程的启动配置。"""

import argparse
from pathlib import Path
from harnessvla.robots.components.fast_wam import USES_SESSIONS as USES_SESSIONS
from harnessvla.robots.components.fast_wam.adapter import ADAPTERS as ADAPTERS

OPTION_FIELDS = ("fast_wam_config", "fast_wam_dataset_stats")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    backend_options = parser.add_argument_group(
        "Fast-WAM local options",
        "For local Fast-WAM deployment; both files below are required.\n"
        "Append to your platform/task/planner command (replace example paths):\n"
        "  --am-backend fast-wam --am-checkpoint /models/fast-wam.pt \\\n"
        "    --am-python /envs/fast-wam/bin/python \\\n"
        "    --fast-wam-config /models/worker.yaml \\\n"
        "    --fast-wam-dataset-stats /models/dataset_stats.json",
    )
    backend_options.add_argument("--fast-wam-config", metavar="YAML", help="LIBERO: RLinf model YAML; RoboTwin: resolved model/processor YAML (required)")
    backend_options.add_argument("--fast-wam-dataset-stats", metavar="JSON", help="Checkpoint dataset statistics (required)")
    for field in OPTION_FIELDS:
        backend_options.add_argument("--" + field.removeprefix("fast_").replace("_", "-"), dest=field, default=argparse.SUPPRESS, help=argparse.SUPPRESS)


def validate_options(args: argparse.Namespace) -> None:
    """检查本地权重、模型配置和数据统计资源。"""
    for field in ("am_checkpoint", *OPTION_FIELDS):
        value = getattr(args, field, None)
        if not value or not Path(value).expanduser().is_file():
            raise ValueError(f"--{field.replace('_', '-')} must reference a local file")
    args.am_checkpoint = str(Path(args.am_checkpoint).expanduser().resolve())


def worker_arguments(args: argparse.Namespace) -> list[str]:
    """返回 Fast-WAM 模型工作进程参数。"""
    return [
        "--config",
        str(Path(args.fast_wam_config).expanduser().resolve()),
        "--dataset-stats",
        str(Path(args.fast_wam_dataset_stats).expanduser().resolve()),
    ]
