# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""提供 robodojo 的机器人配置与工具集工厂。"""

from environments.simulation.robodojo.register_robot_environment import get_robot_spec, get_toolkit

__all__ = ["get_robot_spec", "get_toolkit"]
