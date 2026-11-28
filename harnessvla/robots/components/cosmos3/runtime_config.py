# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析 Cosmos3 资源、环境和参数，生成模型工作进程的启动配置。"""

import argparse
from pathlib import Path
from harnessvla.robots.components.cosmos3 import USES_SESSIONS as USES_SESSIONS
from harnessvla.robots.components.cosmos3.adapter import ADAPTERS as ADAPTERS

OPTION_FIELDS = ("cosmos3_config", "cosmos3_sglang_endpoint")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    backend_options = parser.add_argument_group(
        "Cosmos3 local RPC worker",
        "Connect the RPC worker to a separately deployed Cosmos3 SGLang service. The checkpoint and RLinf configuration must match that service.",
    )
    backend_options.add_argument("--cosmos3-config", metavar="YAML", help="Resolved RLinf rollout/model and env configuration (required)")
    backend_options.add_argument("--cosmos3-sglang-endpoint", metavar="URL", help="Native SGLang action service, e.g. http://127.0.0.1:30000 (required)")


def validate_options(args: argparse.Namespace) -> None:
    """校验 RLinf 策略配置与原生服务地址。"""
    if not args.cosmos3_config or not Path(args.cosmos3_config).expanduser().is_file():
        raise ValueError("--cosmos3-config must reference a local file")
    if not args.cosmos3_sglang_endpoint:
        raise ValueError("--cosmos3-sglang-endpoint must reference a deployed Cosmos3 service")


def worker_arguments(args: argparse.Namespace) -> list[str]:
    """向 RPC 入口传递模型专属配置。"""
    return ["--config", str(Path(args.cosmos3_config).expanduser().resolve()), "--sglang-endpoint", args.cosmos3_sglang_endpoint]
