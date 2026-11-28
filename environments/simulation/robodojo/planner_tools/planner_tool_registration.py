# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""组装观测、感知和运动工具，只暴露所选模型的动作工具，保存状态与探索记录。"""

from __future__ import annotations
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from environments.simulation.robodojo.planner_tools.robot_action_primitives import RoboDojoPrimitives
from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import ExecutionSyncError
from harnessvla.dashboard.dashboard_events import DashboardEventSink
from harnessvla.session import EnvState
from harnessvla.session.env_capture import CapturingEnvClient
from harnessvla.tools import Toolkit, ToolResult, iter_tools, tool
from harnessvla.utils.run_logging import get_logger, get_output_dir

logger = get_logger(__name__)

OBSERVATION_TOOLS = frozenset({"view_env_state", "segment", "back_project", "sample_world_xyz", "query_world_map"})
MOTION_TOOLS = frozenset({"move_to", "rotate_wrist", "set_gripper", "release"})
policy_tools = {"vpp2": "vpp2_act", "awomo05": "awomo05_act", "pi05": "pi05_act"}

if TYPE_CHECKING:
    from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import RoboDojoEnvClient
    from harnessvla.memory.task_memory_manager import MemoryManager


class RoboDojoToolkit(Toolkit):
    """组装 RoboDojo 工具，公平评测限制文件和诊断能力。"""

    def __init__(
        self,
        *,
        primitives_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        eval_fair: bool = False,
        mode: str = "evaluation",
        attempts_per_session: int = 5,
        state_output_dir: Path | str | None = None,
    ) -> None:
        from environments.simulation.robodojo.planner_tools import arm_actions_and_observations as robodojo_tools

        self.eval_fair = eval_fair
        if eval_fair and primitives_kwargs.get("vla_backend") == "awomo05":
            raise ValueError("Stateful policy execution is not supported in eval-fair")

        if mode not in {"evaluation", "exploration"}:
            raise ValueError(f"unsupported mode: {mode}")
        if attempts_per_session < 0:
            raise ValueError("attempts_per_session must be nonnegative")
        if eval_fair and mode == "exploration":
            raise ValueError("eval-fair cannot enable exploration")
        self._mode = mode
        self._attempt = 1
        self._attempts_per_session = attempts_per_session
        if eval_fair and not getattr(primitives_kwargs.get("env"), "eval_fair", False):
            raise ValueError("eval-fair requires a mode-validated environment client")
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)
        if self._mode == "exploration":
            self.raise_if_cancelled()
            primitives_kwargs["env"].reset()
        self.init_primitives(primitives_kwargs=primitives_kwargs)
        try:
            self.register_robodojo_tools(primitives_kwargs.get("vla_backend", "vpp2"))
            self._publish_step(robodojo_tools.dump_state(self._primitives, self._state, log=None))
        except Exception:
            try:
                self._primitives.close()
            except Exception:
                logger.warning("Failed to release primitives after startup error", exc_info=True)
            raise

    def flash_observation(self) -> dict:
        """刷新 Flash 实时定位使用的公开观测。"""
        from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import public_observation

        if not self.eval_fair:
            raise RuntimeError("Flash requires eval-fair toolkit")
        observation = public_observation(self._primitives.env.get_obs())
        self._primitives._last_obs = observation
        return observation

    def init_primitives(self, *, primitives_kwargs: dict[str, Any]) -> None:
        """使用运行时持有的环境开启新轨迹。"""
        self._pending_perception = []
        self._state.reset()
        environment = primitives_kwargs["env"]
        self._primitives = RoboDojoPrimitives(
            env=CapturingRoboDojoEnvClient(environment, self._state, capture_call=partial(capture_robodojo_call, environment)),
            sam3_client=primitives_kwargs.get("sam3_client"),
            vla_client=primitives_kwargs.get("vla_client"),
            vla_backend=primitives_kwargs.get("vla_backend", "vpp2"),
            check_cancelled=self.raise_if_cancelled,
            exploration=self._mode == "exploration",
        )

    def solved(self) -> bool:
        """规划结束后读取官方成功判定。"""
        if self.eval_fair:
            return False  # Plan completion is not an official task verdict.
        return self._primitives.env.is_success()

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        """收集原生得分供收尾使用，不公开为工具。"""
        if self.eval_fair or success is None:
            return {"score": None}
        if success:
            return {"score": 100.0}
        try:
            return {"score": self._primitives.env.get_score()}
        except Exception as exception:
            return {"score": None, "score_error": f"{type(exception).__name__}: {exception}"}

    def register_robodojo_tools(self, vla_backend: str) -> None:
        from environments.simulation.robodojo.planner_tools import arm_actions_and_observations as robodojo_tools

        policy_tool = policy_tools[vla_backend] if self._primitives.vla_client is not None else None
        for definition in iter_tools(robodojo_tools):
            if definition.name not in OBSERVATION_TOOLS:
                continue
            resources = {"state": self._state}
            if definition.name in {"sample_world_xyz", "query_world_map"}:
                resources = {"env_state": self._state}
            elif definition.name == "segment":
                resources["primitives"] = self._primitives
            bound = definition.with_handler(partial(definition, **resources))
            if not self.eval_fair and definition.name in {"segment", "back_project"}:
                bound = bound.with_handler(partial(self._call_robodojo_tool, bound))
            self.add_tool(bound)
        for definition in iter_tools(self._primitives):
            if definition.name in policy_tools.values() and definition.name != policy_tool:
                continue
            if definition.name == "finish":
                definition = definition.with_handler(partial(self._call_robodojo_tool, definition))
            self.add_tool(definition, replace=definition.name == "finish")
        self.add_tool(self.render)
        if self.eval_fair:
            allowed = OBSERVATION_TOOLS | MOTION_TOOLS | {"finish", "render"} | set(policy_tools.values())
            self._tools = {name: entry for name, entry in self._tools.items() if name in allowed}

        if self._mode == "exploration":
            self.add_tool(self._reset_episode)
            self.add_tool(self._primitives.finish.with_handler(self._guarded_finish), replace=True)

    @tool
    def render(self) -> ToolResult:
        """Capture fresh RGB and robot state, plus available geometry for enabled tools."""
        self.raise_if_cancelled()
        return ToolResult(data={"success": True})

    @tool(name="reset")
    def _reset_episode(self) -> ToolResult:
        """Retry the same task/seed/layout in exploration. Re-perceive after reset."""
        if self.solved():
            return ToolResult(data={"error": "reset refused: task already solved"})
        budget = self._attempts_per_session
        if budget and self._attempt >= budget:
            return ToolResult(data={"error": "reset refused: attempt budget exhausted"})
        result = self._primitives.reset()
        self._pending_perception = []
        self._attempt += 1
        return ToolResult(data={**result, "attempt": self._attempt, "notice": "Re-run perception before acting."})

    def _guarded_finish(self, *, status: str, summary: str) -> ToolResult:
        if self._attempts_per_session and self._attempt < self._attempts_per_session and not self.solved():
            return ToolResult(data={"error": "finish refused", "reason": "Attempts remain: archive this attempt, reset and change the plan."})
        return self._call_robodojo_tool(self._primitives.finish, status=status, summary=summary)

    def write_recipe(self, recipe_tag: str) -> str:
        """按调用顺序导出成功尝试的动作和分割记录。"""
        if not self.solved():
            return ""
        records = self._state.records()
        last_reset = max((r.step_idx for r in records if (r.command or {}).get("action") == "reset" and (r.result or {}).get("success") is True), default=-1)
        records = [r for r in records if r.step_idx > last_reset]
        if self._mode == "exploration" and not any(r.terminated for r in records):
            return ""

        def segment_commands(perception: list[dict]) -> list[dict]:
            return [
                {"action": "segment", **event["arguments"]}
                for event in perception
                if event["action"] == "segment" and event["result"].get("found") is True and not event["result"].get("error")
            ]

        recipe = []
        for record in records:
            # Read-only calls precede this action, even when they query an
            # older saved image. Artifact image steps are not invocation order.
            recipe.extend(segment_commands(record.extras.get("perception", [])))
            if (
                (record.command or {}).get("action") in (MOTION_TOOLS | set(policy_tools.values()))
                and not (record.result or {}).get("error")
                and (record.result or {}).get("success") is not False
            ):
                recipe.append(record.command)
        recipe.extend(segment_commands(self._pending_perception))
        name = f"{recipe_tag}_recipe.jsonl"
        destination = EnvState(Path(get_output_dir())) if self._mode == "exploration" else self._state
        destination.save(name, recipe, step=None)
        return str(destination.artifact_path(name, step=None))

    def get_env_state(self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float) -> ToolResult:
        from environments.simulation.robodojo.planner_tools import arm_actions_and_observations as robodojo_tools

        record = robodojo_tools.dump_state(
            self._primitives, self._state, log={"command": command, "result": result, "elapsed_s": elapsed_s}, perception=self._pending_perception
        )
        self._pending_perception = []
        return robodojo_tools.view_env_state(record.step_idx, state=self._state)

    def close(self) -> None:
        """等待工具结束，环境在规划会话间由运行时持有。"""
        drained = False
        try:
            super().close()
            drained = True
        finally:
            try:
                self._primitives.close()
            except ExecutionSyncError:
                if drained:
                    raise
                logger.exception("Failed to close execution after tool cleanup failed")

    def cancel_active_and_wait(self) -> None:
        super().cancel_active_and_wait()
        self._primitives.env.pause_execution()

    def resume_calls(self) -> None:
        self._primitives.env.resume_execution()
        super().resume_calls()

    def _call_robodojo_tool(self, definition, **kwargs):
        name = definition.name
        result = definition(**kwargs)
        if name == "finish" and result.data.get("_finish"):
            try:
                self._primitives.env.end_execution()
            except ExecutionSyncError as exception:
                logger.exception("Failed to close execution after finish")
                result.data.setdefault("error", str(exception))
        if not self.eval_fair and name in {"segment", "back_project"}:
            import copy

            self._pending_perception.append(copy.deepcopy({"action": name, "arguments": kwargs, "result": result.to_dict()}))
        return result


class CapturingRoboDojoEnvClient(CapturingEnvClient):
    def step_joint_update(self, arm: str, arm_qpos: list[float] | None = None, gripper: float | None = None) -> dict[str, Any]:
        return self._execute("step_joint_update", arm=arm, arm_qpos=arm_qpos, gripper=gripper)


def capture_robodojo_call(env: RoboDojoEnvClient, method: Literal["step", "step_joint_update"], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """执行 RoboDojo 动作并采集观测。"""
    post_execution_error = None
    try:
        response = getattr(env, method)(*args, capture=True, **kwargs)
    except ExecutionSyncError as exc:
        if exc.feedback is None or not exc.feedback["executed_actions"]:
            raise
        response = exc.feedback["capture"]
        post_execution_error = exc
    result = response["result"]
    obs, reward, done, info = result if method == "step" else response["step_result"]
    if not info["executed_actions"]:
        return {"result": result, "steps": []}
    action = response["action"]

    def observation_payload(obs):
        if not isinstance(obs, dict):
            return {
                "format": "robodojo.observation",
                "data": None,
                "completeness": "partial",
                "missing": {"": {"reason": "capture_failed", "detail": "Environment did not return an observation."}},
            }
        return {
            "format": "robodojo.observation",
            "data": obs,
            "completeness": "complete",
            "inline_array_paths": tuple(f"/state/{key}" for key in obs.get("state", {})),
        }

    return {
        "result": result,
        "post_execution_error": post_execution_error,
        "before_observation": observation_payload(response["before_observation"]),
        "steps": [
            {
                "action": {
                    "format": f"robodojo.action.{response['action_type']}",
                    "data": action,
                    "completeness": "complete",
                    "inline_array_paths": tuple(f"/{key}" for key in action),
                },
                "after_observation": observation_payload(obs),
                "result": {"format": "robodojo.step_result", "data": {"reward": reward, "done": done, "info": info}, "completeness": "complete"},
            }
        ],
    }
