# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""根据所用动作模型选择对应的经验库版本。"""

from __future__ import annotations
from argparse import Namespace
from collections.abc import Mapping
from harnessvla.planner.planner_interface import resolve_model
from harnessvla.utils.run_logging import get_logger

logger = get_logger("memory")


def validate_options(args: Namespace) -> None:
    """使用本地记忆目录时拒绝远程语料选择参数。"""
    if getattr(args, "memory_version", "auto") != "auto" and (getattr(args, "explore", False) or getattr(args, "memory_profile", None) == "local"):
        raise ValueError("--memory-version requires --memory-profile hf; local memory and exploration use --memory-dir")


def select_model_version(
    version: str = "auto", *, model: str | None = None, planner: str = "api", model_versions: Mapping[str, str], default_version: str
) -> str:
    """选择已发布记忆库，不改变规划推理强度。"""
    if version not in {"auto", default_version, *model_versions.values()}:
        raise ValueError(f"Unknown memory version: {version!r}")
    if version != "auto":
        return version
    resolved_version = resolve_model(planner, model)
    name = resolved_version.rsplit(":", 1)[-1].lower() if resolved_version else ""
    if name in model_versions:
        return model_versions[name]
    logger.warning("No memory mapping for model %r (%s); using %s. Use --memory-version to select explicitly.", resolved_version, planner, default_version)
    return default_version
