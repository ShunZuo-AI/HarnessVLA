# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""包入口，惰性导出机器人注册和工具工厂，避免发现机器人时加载仿真与模型。"""

from typing import Any

factory_names = ("get_robot_spec", "get_toolkit")

__all__ = list(factory_names)


def __getattr__(name: str) -> Any:
    """首次使用时加载机器人工厂，保持通用帮助入口轻量。"""
    if name not in factory_names:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from environments.simulation.efe import register_robot_environment as robot_spec

    return getattr(robot_spec, name)
