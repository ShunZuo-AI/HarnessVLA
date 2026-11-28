# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，组装此机器人供 Agent 使用的工具，并接入统一状态记录。"""

from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from environments.real_world.franka.planner_tools import arm_actions_and_observations as franka_tools
from environments.real_world.franka.recorded_task_replay.recorded_states_and_poses import fingerprint
from environments.real_world.franka.robot_observations import camera_pixels_to_robot_coordinates as franka_perception
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.session import EnvState
from harnessvla.tools import ToolResult, iter_tools
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.run_logging import get_output_dir

if TYPE_CHECKING:
    from harnessvla.memory.task_memory_manager import MemoryManager


class FrankaToolkit(Toolkit):
    """组合公共工具和单臂 Franka 安全控制原语。"""

    _tools_module = franka_tools
    _primitives_cls = franka_tools.FrankaPrimitives

    def __init__(
        self, *, runtime_kwargs: dict[str, Any], dashboard_events: DashboardEventSink, memory: MemoryManager, state_output_dir: Path | str | None = None
    ) -> None:
        runtime_kwargs = dict(runtime_kwargs)
        self.flash_options = runtime_kwargs.pop("flash_options", None)
        self._flash_solved = False
        recording_fingerprint = fingerprint()
        episode_state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(dashboard_events=dashboard_events, state=episode_state, memory=memory)
        self._primitives = self._primitives_cls(check_cancelled=self.raise_if_cancelled, **runtime_kwargs)
        self.register_robot_tools()
        self._state.reset()
        self._state.save("recording_fingerprint.json", recording_fingerprint, step=None)
        record = self._tools_module.dump_state(self._primitives, self._state, command=None, result=None, elapsed_s=None)
        self._publish_step(record)

    def register_robot_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        for definition in iter_tools(self._tools_module, franka_perception):
            self.add_tool(definition.with_handler(partial(definition, state=self._state)))

    def solved(self) -> bool:
        """返回操作员确认的 Flash 回放结果。"""
        return self._flash_solved

    def refresh_flash_state(self) -> None:
        """采集当前相机和末端状态，不重置或运动。"""
        record = self._tools_module.dump_state(self._primitives, self._state, command={"action": "flash_observe"}, result={"ok": True}, elapsed_s=0.0)
        self._publish_step(record)

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        record = self._tools_module.dump_state(self._primitives, self._state, command=command, result=result, elapsed_s=elapsed_s)
        output = self._tools_module.view_env_state(record.step_idx, state=self._state)
        output.data["agent_elapsed_s"] = elapsed_s
        return output
