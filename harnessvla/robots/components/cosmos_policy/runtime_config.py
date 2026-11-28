# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析 Cosmos Policy 资源、环境和参数，生成模型工作进程的启动配置。"""

import argparse
import os
from pathlib import Path
from harnessvla.robots.components.cosmos_policy import USES_SESSIONS as USES_SESSIONS
from harnessvla.robots.components.cosmos_policy.adapter import ADAPTERS as ADAPTERS

OPTION_FIELDS = ("cosmos_text_embeddings", "predict_future", "cosmos_cached_instructions_only")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    backend_options = parser.add_argument_group(
        "Cosmos Policy local options",
        "For local Cosmos deployment; all options below are optional.\n"
        "Append to your platform/task/planner command (replace example paths):\n"
        "  --am-backend cosmos-policy --am-checkpoint /models/cosmos \\\n"
        "    --am-python /envs/cosmos/bin/python --am-root /src/cosmos\n"
        "COSMOS_POLICY_PYTHON and COSMOS_POLICY_ROOT provide path defaults.",
    )
    backend_options.add_argument("--cosmos-text-embeddings", metavar="PATH", help="T5 embedding cache (default: checkpoint's libero_t5_embeddings.pkl)")
    backend_options.add_argument("--predict-future", action="store_true", help="Enable future-state/value outputs (currently supported by Cosmos Policy)")
    backend_options.add_argument("--cosmos-cached-instructions-only", action="store_true", help="Use only cached Cosmos instructions")
    # Existing launch commands retain their aliases without crowding --help.
    for alias, field in (("--wam-text-embeddings", "cosmos_text_embeddings"), ("--wam-cached-instructions-only", "cosmos_cached_instructions_only")):
        backend_options.add_argument(
            alias, dest=field, action="store" if field == "cosmos_text_embeddings" else "store_true", default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )


def validate_options(args: argparse.Namespace) -> None:
    """解析 Cosmos 环境默认值并校验工作目录。"""
    checkpoint = Path(args.am_checkpoint).expanduser().resolve()
    if not checkpoint.exists():
        raise ValueError("--am-checkpoint must reference a local Cosmos Policy checkpoint")
    args.am_checkpoint = str(checkpoint)
    args.am_python = args.am_python or os.getenv("COSMOS_POLICY_PYTHON")
    args.am_root = args.am_root or os.getenv("COSMOS_POLICY_ROOT")
    if not args.am_root:
        raise ValueError("--am-root must reference the provisioned Cosmos environment")


def worker_arguments(args: argparse.Namespace) -> list[str]:
    """返回 Cosmos 模型工作进程参数。"""
    result = []
    for field, option in (("predict_future", "--predict-future"), ("cosmos_cached_instructions_only", "--cached-instructions-only")):
        if getattr(args, field, False):
            result.append(option)
    if args.cosmos_text_embeddings:
        result += ["--text-embeddings", str(Path(args.cosmos_text_embeddings).expanduser().absolute())]
    return result
