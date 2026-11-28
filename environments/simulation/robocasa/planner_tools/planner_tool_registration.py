# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robocasa 接入，组装此机器人供 Agent 使用的工具，并接入统一状态记录。"""

from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
import numpy as np
from environments.simulation.robocasa.planner_tools import arm_actions_and_observations as robocasa_tools
from environments.simulation.robocasa.robot_connection_and_control.robot_command_server import default_cams
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.session import EnvState
from harnessvla.session.env_capture import CapturingEnvClient
from harnessvla.tools import ToolResult, iter_tools
from harnessvla.tools.direct_action import direct_action_tool
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.run_logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from environments.simulation.robocasa.robot_connection_and_control.robot_command_client import RoboCasaEnvClient
    from harnessvla.memory.task_memory_manager import MemoryManager

logger = get_logger("robocasa_toolkit")


class RoboCasaToolkit(Toolkit):
    """提供 RoboCasa 机器人工具集。"""

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        enable_direct_action: bool = False,
        mode: str = "evaluation",
        attempts_per_session: int = 0,
        state_output_dir: Path | str | None = None,
    ) -> None:
        """组装 RoboCasa 动作原语与工具。"""
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported RoboCasa toolkit mode: {mode!r}")
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = max(0, int(attempts_per_session))
        self.init_primitives(runtime_kwargs={**runtime_kwargs, "allow_reset": mode == "exploration"})
        self.register_robocasa_tools()
        if enable_direct_action:
            self.add_tool(direct_action_tool(self._primitives.env.action_specs, self._primitives.execute_action))

    def register_robocasa_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        for definition in iter_tools(robocasa_tools):
            handler = definition if definition.name == "finish" else partial(definition, state=self._state)
            self.add_tool(definition.with_handler(handler), replace=definition.name == "finish")

        if self._mode == "exploration":
            self.add_tool(self._primitives.reset.with_handler(self._reset_episode), replace=True)
            self.add_tool(robocasa_tools.finish.with_handler(partial(self._guarded_finish, robocasa_tools.finish)), replace=True)

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        budget = self._attempts_per_session
        if budget and not self.solved() and self._attempt < budget:
            payload = {
                "error": "finish refused",
                "reason": (f"This session has {budget - self._attempt} of its {budget} attempts left. Archive the attempt, reset, and change the plan."),
            }
            return ToolResult(data=payload)
        return inner(**kwargs)

    def _reset_episode(self) -> ToolResult:
        if self.solved():
            payload = {"error": "reset refused", "reason": "The task is already solved; save artifacts and finish."}
            return ToolResult(data=payload)
        budget = self._attempts_per_session
        if budget and self._attempt >= budget:
            payload = {
                "error": "reset refused",
                "reason": (f"This session's attempt budget is spent ({budget} attempts). Update the handoff notes and finish this session."),
            }
            return ToolResult(data=payload)
        result_fields = self._primitives.reset().to_dict()
        if result_fields.get("error"):
            payload = result_fields
            return ToolResult(data=payload)
        self._attempt += 1
        payload = {**result_fields, "attempt": self._attempt, "notice": "Fresh episode started. Re-run perception before acting."}
        return ToolResult(data=payload)

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()
        record = robocasa_tools.dump_state(self._primitives, self._state, log={"command": command, "result": result, "elapsed_s": elapsed_s})
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    candidate = f"action_{command['action']}.mp4"
                    self._state.save(candidate, frames, step=record.step_idx, fps=20)
            except Exception as e:
                logger.warning("failed to save action clip for step %s: %s", record.step_idx, e)
        out = robocasa_tools.view_env_state(record.step_idx, state=self._state)
        out.data["agent_elapsed_s"] = elapsed_s
        if result.get("interrupted"):
            out.data.update(result)
        return out

    def init_primitives(self, *, runtime_kwargs: dict[str, Any]) -> None:
        """清理旧产物、构建原语并记录初始状态。"""
        self._state.reset()

        from environments.simulation.robocasa.planner_tools.robot_action_primitives import RoboCasaPrimitives

        runtime_kwargs = dict(runtime_kwargs)
        if self._mode == "evaluation":
            environment = runtime_kwargs["env_client"]
            runtime_kwargs["env_client"] = CapturingEnvClient(environment, self._state, capture_call=partial(capture_robocasa_call, environment))
        primitives = RoboCasaPrimitives(check_cancelled=self.raise_if_cancelled, **runtime_kwargs)
        # 探索模式避免重复重置并丢弃刚采样的回合。
        if self._mode == "evaluation":
            primitives.reset()
        primitives.start_recording()
        self._action_frame_cursor = primitives.recorded_frame_count()
        record = robocasa_tools.dump_state(primitives, self._state, log=None)
        try:
            self._state.save("success_criteria.md", primitives.dump_success_criteria(), step=None)
        except Exception as e:
            logger.warning("failed to save success_criteria.md: %s", e)
        self._primitives = primitives
        self._publish_step(record)

    def close(self) -> None:
        """通过状态存储写入代理端视频缓冲。"""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as e:
            logger.warning("failed to save episode video: %s", e)

    def solved(self) -> bool:
        """读取最后环境状态中的成功标记。"""
        record = self._state.latest_record()
        return bool(record is not None and record.extras.get("success", False))

    def write_recipe(self, recipe_tag: str) -> str:
        """从状态轨迹写入 RoboCasa 回放计划。"""
        return robocasa_tools.write_recipe_from_states(self._state, recipe_tag, output_dir=get_output_dir() if self._mode == "exploration" else None)


def capture_robocasa_call(env: RoboCasaEnvClient, method: Literal["step"], flat_action: Any) -> dict[str, Any]:
    """执行 RoboCasa 动作并采集观测。"""

    def observation_payload(obs):
        return {
            "format": "robocasa.observation",
            "data": {**obs, "images": {camera: env.render_camera(camera) for camera in default_cams}},
            "completeness": "complete",
            "inline_array_paths": tuple(f"/{key}" for key, value in obs.items() if isinstance(value, np.ndarray) and value.ndim <= 1),
        }

    before = observation_payload(env.last_obs)
    result = getattr(env, method)(flat_action)
    obs, reward, done, info = result
    return {
        "result": result,
        "before_observation": before,
        "before_observation_cached": True,
        "steps": [
            {
                "action": {
                    "format": "robocasa.action",
                    "data": np.asarray(flat_action, dtype=np.float64).reshape(-1),
                    "completeness": "complete",
                    "inline_array_paths": ("",),
                },
                "after_observation": observation_payload(obs),
                "result": {"format": "robocasa.step_result", "data": {"reward": reward, "done": done, "info": info}, "completeness": "complete"},
            }
        ],
    }
