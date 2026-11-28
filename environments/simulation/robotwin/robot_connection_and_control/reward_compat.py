# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为已固定的 RoboTwin runtime 奖励接口问题提供兼容处理。"""

from __future__ import annotations
import importlib
from typing import Any


def install_native_reward_compat(task_name: str) -> bool:
    """按需适配旧版 place_fan 奖励构造器。"""
    if task_name != "place_fan":
        return False

    task_module = importlib.import_module("robotwin.envs.place_fan")
    native_reward_class = task_module.Reward
    if getattr(native_reward_class, "_harnessvla_place_fan_compat", False):
        return False

    class PlaceFanRewardCompat(native_reward_class):
        """根据旧参数构造对应的串行奖励。"""

        _harnessvla_place_fan_compat = True

        def __new__(cls, *, subtasks: list[Any], transition_rewards: list[float]) -> Any:
            del cls
            return native_reward_class.build_top({"type": "Serial", "subtasks": subtasks, "transition_rewards": transition_rewards})

    task_module.Reward = PlaceFanRewardCompat
    return True
