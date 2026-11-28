# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供 dual_franka 的机器人配置与工具集工厂。"""

from environments.real_world.dual_franka.register_robot_environment import get_robot_spec, get_toolkit

__all__ = ["get_robot_spec", "get_toolkit"]
