# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供 LIBERO 任务套件名称和不同仿真版本的路由。"""

import os

libero_suite_names = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
    "libero_object_task",
    "libero_object_swap",
    "libero_object_lan",
    "libero_object_object",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_goal_lan",
    "libero_goal_object",
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_spatial_lan",
    "libero_spatial_object",
    "libero_10_task",
    "libero_10_swap",
    "libero_10_lan",
    "libero_10_object",
)


def suite_variant(suite: str) -> str:
    """从共享目录选择标准任务集或 Pro 扰动。"""
    if suite not in libero_suite_names:
        raise ValueError(f"Unknown LIBERO suite: {suite!r}")
    return "standard" if suite.count("_") == 1 else "pro"


def resolve_libero_type(suite: str, requested: str | None) -> str:
    """优先使用显式环境配置，否则按任务集推断。"""
    inferred_variant = suite_variant(suite)
    variant = requested or os.environ.get("LIBERO_TYPE") or inferred_variant
    if variant not in ("standard", "pro", "plus"):
        raise ValueError(f"Unknown LIBERO variant: {variant!r}")
    if inferred_variant == "pro" and variant != "pro":
        raise ValueError(f"Suite {suite} requires --libero-type pro")
    return variant
