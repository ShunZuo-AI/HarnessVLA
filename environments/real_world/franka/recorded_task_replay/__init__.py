# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""按需加载 franka 的 Flash 回放入口。"""

from typing import Any, Callable


def replay_card(toolkit: Any, cell_tag: str, note: Callable[[str], None]) -> dict:
    """延迟加载运行依赖并调用机器人 Flash 钩子。"""
    from environments.real_world.franka.recorded_task_replay.run_replay_plan import replay_card as replay_saved_card

    return replay_saved_card(toolkit, cell_tag, note)
