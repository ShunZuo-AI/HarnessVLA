# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""包入口，惰性导出机器人注册和工具工厂，避免发现机器人时加载仿真与模型。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from environments.simulation.robotwin.register_robot_environment import get_robot_spec, get_toolkit

__all__ = ["get_robot_spec", "get_toolkit"]


def __getattr__(name: str) -> Any:
    """按需加载运行工厂，避免控制模块提前加载依赖。"""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from environments.simulation.robotwin import register_robot_environment as robot_spec

    return getattr(robot_spec, name)
