# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""libero 接入，组装此机器人供 Agent 使用的工具，并接入统一状态记录。"""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
import numpy as np
from environments.simulation.libero.planner_tools import arm_actions_and_observations as libero_tools
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.session import EnvState
from harnessvla.session.env_capture import CapturingEnvClient
from harnessvla.tools import ToolResult, iter_tools
from harnessvla.tools.declare_planner_tools import tool
from harnessvla.tools.direct_action import direct_action_tool
from harnessvla.tools.schedule_planner_tools import Toolkit
from harnessvla.utils.run_logging import get_logger, get_output_dir

if TYPE_CHECKING:
    from environments.simulation.libero.robot_connection_and_control.robot_command_client import LiberoEnvClient
    from harnessvla.memory.task_memory_manager import MemoryManager
    from toolkits.geometry.local_point_agent import VisualGrounder

logger = get_logger("libero_toolkit")


class LiberoToolkit(Toolkit):
    """提供 LIBERO 机器人工具集。"""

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
        policy_kind: str = "vla",
        generic_tools: bool = False,
        geometry_grounder: VisualGrounder | None = None,
    ) -> None:
        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported LIBERO toolkit mode: {mode!r}")
        sam3 = runtime_kwargs.get("sam3_client")
        generic_tools = generic_tools or geometry_grounder is not None
        if generic_tools and sam3 is None:
            raise ValueError("Generic localization requires a SAM3 client.")
        self._state_output_dir = Path(state_output_dir or get_output_dir())
        state = EnvState(self._state_output_dir)
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)
        self._mode = mode
        self._policy_kind = policy_kind
        self._solved: bool = False
        self._attempt: int = 1
        # Bound the resettable attempts owned by this planner session.
        self._attempts_per_session: int = max(0, int(attempts_per_session))
        self._session_attempt: int = 1
        self.init_primitives(runtime_kwargs=runtime_kwargs)
        self.register_libero_tools(generic_tools=generic_tools)
        self._geometry = None
        if generic_tools:
            from environments.simulation.libero.robot_observations.geometry_observation_provider import LiberoGeometryObservations
            from toolkits.back_project import back_project
            from toolkits.segment_image_objects import SegmentTool

            observations = LiberoGeometryObservations(state)
            self.add_tool(back_project.with_handler(partial(back_project, observations=observations)))
            self.add_tool(SegmentTool(observations=observations, state=state, segmenter=sam3).segment)
            if geometry_grounder is not None:
                from toolkits.geometry.geometry_tool import GeometryTool

                self._geometry = GeometryTool(
                    state=state, grounder=geometry_grounder, segmenter=sam3, observations=observations, check_cancelled=self.raise_if_cancelled
                )
                self.add_tool(self._geometry.geometry)
        if policy_kind == "wam":
            finish = self._tools["finish"]
            self.add_tool(
                replace(
                    finish.with_handler(partial(self._wam_finish, finish)),
                    description="End the episode with its observed outcome. Success requires native environment success.",
                ),
                replace=True,
            )
        if enable_direct_action:
            self.add_tool(direct_action_tool(self._primitives.env.action_specs, partial(self._execute_primitive, self._primitives.execute_action)))

    # Registration
    def register_libero_tools(self, *, generic_tools: bool) -> None:
        for definition in iter_tools(libero_tools):
            if generic_tools and definition.name == "back_project":
                continue
            self.add_tool(definition.with_handler(partial(definition, state=self._state)))
        for definition in iter_tools(self._primitives):
            if generic_tools and definition.name == "segment":
                continue
            excluded = {"pi0_pick", "pi0_doubled"} if self._policy_kind == "wam" else {"wam_act"}
            if definition.name in excluded:
                continue
            if definition.name == "segment":
                definition = definition.with_handler(partial(definition, state=self._state))
            else:
                definition = definition.with_handler(partial(self._execute_primitive, definition))
            self.add_tool(definition)
        if self._mode == "exploration":
            self.add_tool(self._reset_episode)
            finish = self._tools["finish"]
            self.add_tool(finish.with_handler(partial(self._guarded_finish, finish)), replace=True)

    def _execute_primitive(self, handler: Callable[..., ToolResult], **kwargs: Any) -> ToolResult:
        environment = self._primitives.env
        if self._policy_kind == "wam" and (environment.terminated or environment.truncated):
            status = "success" if environment.terminated else "failure"
            raise ValueError(f"Episode already ended; no further motion is allowed. Call finish with status={status!r}.")
        return handler(**kwargs)

    def _wam_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        """仅环境原生判定成功时接受成功结论。"""
        if kwargs.get("status") == "success" and not self.solved():
            return ToolResult(
                data={
                    "error": "finish refused: success requires native terminated=true",
                    "terminated": self._primitives.env.terminated,
                    "truncated": self._primitives.env.truncated,
                    "reason": "Inspect the current state. Continue if the episode is active; report failure if it was truncated.",
                }
            )
        return inner(**kwargs)

    def _guarded_finish(self, inner: Any, **kwargs: Any) -> ToolResult:
        """尝试次数未耗尽时拒绝结束未完成任务。"""
        budget = self._attempts_per_session
        if budget and not self.solved() and self._session_attempt < budget:
            remaining = budget - self._session_attempt
            return ToolResult(
                data={
                    "error": "finish refused",
                    "reason": f"This session has {remaining} of its {budget} attempts left and the task is not solved. Archive this attempt, call `reset`, and try another approach.",
                }
            )
        return inner(**kwargs)

    @tool(name="reset")
    def _reset_episode(self, reason: str) -> ToolResult:
        """EXPLORE MODE ONLY. Abandon the current episode and restore the same initial scene. Archive the failed attempt first and state which strategy lever will change in the next attempt.

        Args:
            reason: Why this episode is unrecoverable and what will change.
        """
        budget = self._attempts_per_session
        if budget and self._session_attempt >= budget:
            return ToolResult(
                data={
                    "error": "reset refused",
                    "reason": f"This session's attempt budget is spent ({budget} attempts). Archive the attempt, update the handoff notes, and call `finish` so the next session can continue.",
                }
            )
        self._attempt += 1
        self._session_attempt += 1
        result = self._primitives.reset_episode(reason=reason)
        if self._geometry is not None:
            self._geometry.reset_cache()
        result["attempt"] = self._attempt
        result["notice"] = f"Episode restarted; this is attempt {self._attempt}. The original layout was restored. Re-run perception before acting."
        return ToolResult(data=result)

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        frame_start = self._action_frame_cursor
        self._action_frame_cursor = self._primitives.recorded_frame_count()
        record = libero_tools.dump_state(self._primitives, self._state, log={"command": command, "result": result, "elapsed_s": elapsed_s})
        self._solved |= record.terminated
        if self._dashboard_events.enabled:
            try:
                frames = self._primitives.frame_slice(frame_start)
                if frames:
                    candidate = f"action_{command['action']}.mp4"
                    self._state.save(candidate, frames, step=record.step_idx, fps=20)
            except Exception as e:
                logger.warning("failed to save action clip for step %s: %s", record.step_idx, e)
        out = libero_tools.view_env_state(record.step_idx, state=self._state)
        out.data["agent_elapsed_s"] = elapsed_s
        if self._policy_kind == "wam" and (record.terminated or record.truncated):
            status = "success" if record.terminated else "failure"
            out.data["next_action"] = f"Episode ended. Call finish with status={status!r}; further motion is invalid."
        if result.get("interrupted"):
            out.data.update(result)
        return out

    @property
    def primitives(self) -> "libero_tools.LiberoPrimitives":
        """返回当前工具集使用的动作原语。"""
        return self._primitives

    def init_primitives(self, *, runtime_kwargs: dict[str, Any]) -> None:
        """清理旧产物、构建动作原语并记录初始状态。"""
        self._state.reset()

        runtime_kwargs = dict(runtime_kwargs)
        if self._mode == "evaluation":
            environment = runtime_kwargs["env"]
            runtime_kwargs["env"] = CapturingEnvClient(environment, self._state, capture_call=partial(capture_libero_call, environment))
        primitives = libero_tools.LiberoPrimitives(check_cancelled=self.raise_if_cancelled, policy_kind=self._policy_kind, **runtime_kwargs)
        primitives.reset()
        primitives.start_recording()
        self._action_frame_cursor = primitives.recorded_frame_count()
        record = libero_tools.dump_state(primitives, self._state, log=None)
        self._primitives = primitives
        self._publish_step(record)

    def close(self) -> None:
        """关闭工具集时保存回合视频。"""
        super().close()
        try:
            frames = self._primitives.stop_recording()
            if frames:
                self._state.save("episode.mp4", frames, step=None, fps=20)
        except Exception as e:
            # The runner is in the cleanup path; never let a video save
            # abort it.
            logger.warning(f"failed to save episode video: {e}")

    def solved(self) -> bool:
        """判断本次运行是否已完成任务。"""
        return self._solved

    def write_recipe(self, recipe_tag: str) -> str:
        """从状态轨迹写入 LIBERO 回放计划。"""
        return libero_tools.write_recipe_from_states(self._state, recipe_tag, output_dir=get_output_dir())


def capture_libero_call(env: LiberoEnvClient, method: Literal["step", "chunk_step"], actions: Any, *, return_all_frames: bool | None = None) -> dict[str, Any]:
    """执行 LIBERO 调用并采集动作与观测。"""
    before = env.last_obs
    if method == "step":
        result = env.step(actions)
        actions = [np.asarray(actions)]
        steps = [result]
    else:
        if return_all_frames is None:
            return_all_frames = env.return_all_frames
        obs, rewards, terminated, truncated, step_infos = env.chunk_step(actions, return_all_frames=True)
        result = (obs if return_all_frames else obs[-1], rewards, terminated, truncated, step_infos)
        actions = np.asarray(actions)
        steps = zip(obs, rewards, terminated, truncated, step_infos)

    def observation_payload(obs):
        return {"format": "libero.observation", "data": obs, "completeness": "complete", "inline_array_paths": ("/states",)}

    return {
        "result": result,
        "before_observation": observation_payload(before),
        "before_observation_cached": True,
        "steps": [
            {
                "action": {"format": "libero.action", "data": action, "completeness": "complete", "inline_array_paths": ("",)},
                "after_observation": observation_payload(obs),
                "result": {
                    "format": "libero.step_result",
                    "data": {"reward": reward, "terminated": terminated, "truncated": truncated, "info": info},
                    "completeness": "complete",
                    "inline_array_paths": ("/info/episode/success_once", "/info/episode/return", "/info/episode/episode_len", "/info/episode/reward"),
                },
            }
            for action, (obs, reward, terminated, truncated, info) in zip(actions, steps)
        ],
    }
