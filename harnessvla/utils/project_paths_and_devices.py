# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""解析仓库、模型、经验库路径和环境变量，以及 GPU 参数。"""

from __future__ import annotations
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path


def add_cuda_device_arg(parser: ArgumentParser, *, device_type: type = int) -> None:
    """注册公共 GPU 设备参数并保留现有默认行为。"""
    parser.add_argument(
        "--cuda-device",
        type=device_type,
        help="Default GPU for local services; per-service CUDA options override it. Services may share GPUs. Omit to use each service's environment/default.",
    )


def resolve_cuda_device(args: Namespace, component: str) -> str | int | None:
    """优先选择服务专属设备，否则使用公共设备配置。"""
    device = getattr(args, f"{component}_cuda_device", None)
    return device if device is not None else getattr(args, "cuda_device", None)


def cuda_device_arguments(args: Namespace, component: str) -> list[str]:
    """为子服务生成 GPU 参数。省略时由子进程选择设备。"""
    device = resolve_cuda_device(args, component)
    return [] if device is None else ["--cuda-device", str(device)]


# Repository / package roots


def get_repo_root() -> Path:
    """返回 HarnessVLA 仓库根目录。"""
    environment = os.environ.get("HARNESSVLA_REPO_ROOT")
    if environment:
        return Path(environment).expanduser().resolve()
    # config.py lives at <repo>/harnessvla/utils/project_paths_and_devices.py
    return Path(__file__).resolve().parents[2]


# Paths derived from the repo root  (callable so tests can override)


def get_memory_dir(robot_name: str) -> Path:
    """返回机器人跨运行共享的记忆目录。"""
    return get_repo_root() / "memory" / robot_name


def get_pi05_checkpoint_path() -> str:
    return os.environ.get("PI05_CHECKPOINT_PATH", "")


def get_libero_type() -> str:
    return os.environ.get("LIBERO_TYPE", "pro")


def get_robot_runtime_directory() -> Path:
    """返回 RPC 服务使用的 RLinf 代码目录。"""
    environment = os.environ.get("HARNESSVLA_RLINF_ROOT") or os.environ.get("RLINF_REPO_PATH")
    if environment:
        return Path(environment).expanduser().resolve()
    return (get_repo_root().parent / "rlinf").resolve()
