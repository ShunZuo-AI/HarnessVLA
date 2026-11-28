# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""实现 pi05_act、move_to、set_gripper 等动作。处理执行预算、分块重规划、取消和错误。"""

from __future__ import annotations
from collections.abc import Callable
from contextlib import nullcontext
from threading import Lock
from typing import Annotated, Literal
import numpy as np
from pydantic import Field
from environments.simulation.robodojo.planner_tools.track_action_execution import ActionSequenceProgress
from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import public_episode_budget
from environments.simulation.robodojo.robot_connection_and_control.robot_command_client import ExecutionSyncError
from environments.simulation.robodojo.robot_tasks.robot_task_definitions import validate_instruction
from harnessvla.session.env_capture import CapturingEnvClient
from harnessvla.tools import ToolResult, tool
from harnessvla.tools.schedule_planner_tools import ToolCancelled
from harnessvla.utils.run_logging import get_logger

logger = get_logger(__name__)


def multiply_wxyz_quaternions(left, right) -> np.ndarray:
    """按 wxyz 顺序相乘；左乘表示在世界坐标系施加旋转。"""
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


class RoboDojoPrimitives:
    """通过环境 RPC 执行有界动作。"""

    def __init__(self, *, env, check_cancelled: Callable[[], None], sam3_client=None, vla_client=None, vla_backend="vpp2", exploration=False):
        self.env = env
        self._check_cancelled = check_cancelled
        self.sam3_client = sam3_client
        self.vla_client = vla_client
        self.exploration = exploration
        self._last_obs = None
        self._segment_index = 0
        self._segment_index_lock = Lock()
        self._uses_awomo05 = vla_backend == "awomo05" and vla_client is not None
        self._awomo05_session_active = False
        self._closed = False
        if self._uses_awomo05:
            try:
                env.register_policy_observer(self._awomo05_execution_event)
            except Exception:
                try:
                    self.close()
                except Exception:
                    logger.warning("Failed to release Awomo05 after startup error", exc_info=True)
                raise

    def close(self) -> None:
        """释放执行状态，环境和模型连接仍由运行时管理。"""
        if self._closed:
            return
        try:
            if self._uses_awomo05:
                self.env.unregister_policy_observer(self._awomo05_execution_event)
        finally:
            self._closed = True
            if self._uses_awomo05:
                self._end_awomo05_episode()

    def reserve_segment_index(self) -> int:
        """分配跨重置保持递增的轨迹产物索引。"""
        with self._segment_index_lock:
            index = self._segment_index
            self._segment_index += 1
        return index

    @staticmethod
    def _public_status(status: dict) -> dict:
        result = public_episode_budget(status)
        if "success" in status:
            result["success"] = status["success"]
        return result

    def _execute_action_sequence(self, action_targets: list[dict], *, policy_actions: bool = False) -> dict:
        """逐条发送动作，以原生反馈决定进度；未知执行结果不重试。"""
        if self._closed:
            raise RuntimeError("Execution was released")
        progress = ActionSequenceProgress(
            requested_action_count=len(action_targets), episode_status=self.env.get_status(), episode_ended=self.env.episode_ended
        )
        for action_target in action_targets:
            if progress.cannot_continue:
                break
            try:
                self._check_cancelled()
                if policy_actions:
                    _, _, _, feedback = self.env.step(action_target)
                    feedback = {**feedback, "episode_status": feedback["status"]}
                else:
                    feedback = self.env.step_joint_update(**action_target)
            except Exception as exception:
                if isinstance(exception, ToolCancelled):
                    self.env.pause_execution()
                progress.record_failure(exception)
                break
            progress.record_feedback(feedback)
            if progress.episode_ended or progress.stop_reason is not None:
                break
        return progress.as_tool_data()

    def _run_policy_chunks(self, *, chunks: int, actions_per_chunk: int, instruction: str, predict_actions: Callable[[], list[dict]]) -> dict:
        """每块预测后执行固定前缀，再从新观测重规划；只累计确认动作。"""
        result = self._execute_action_sequence([])
        executed_action_count = completed_chunks = 0
        for _ in range(chunks):
            if result["stop_reason"] != "completed":
                break
            try:
                self._check_cancelled()
                self.env.require_policy_ready()
                prediction_context = self.env.prediction(instruction) if isinstance(self.env, CapturingEnvClient) else nullcontext()
                with prediction_context:
                    predicted_actions = predict_actions()
                    try:
                        result = self._execute_action_sequence(predicted_actions, policy_actions=True)
                    except Exception as exception:
                        result.update(success=False, stop_reason="runtime_failure", error=str(exception))
                        break
            except ToolCancelled as exception:
                self.env.pause_execution()
                result.update(success=False, stop_reason="cancelled", error=str(exception), code="tool_cancelled", interrupted=True)
                break
            except ExecutionSyncError as exception:
                result.update(success=False, stop_reason="synchronization_lost", error=str(exception), execution_uncertain=exception.execution_uncertain)
                break
            except Exception as exception:
                result.update(success=False, stop_reason="inference_failed", error=str(exception))
                break
            executed_action_count += result["executed_actions"]
            completed_chunks += int(result["completed"])
            if not result["completed"]:
                break
        result.update(
            requested_chunks=chunks,
            executed_chunks=completed_chunks,
            requested_steps=chunks * actions_per_chunk,
            requested_actions=chunks * actions_per_chunk,
            executed_steps=executed_action_count,
            executed_actions=executed_action_count,
            completed=completed_chunks == chunks and "error" not in result,
        )
        return result

    @tool
    def vpp2_act(self, *, instruction: Annotated[str, Field(min_length=1)], chunks: Annotated[int, Field(ge=1)] = 1) -> ToolResult:
        """Execute a natural-language subtask with VPP2. Each chunk predicts 32 native dual-arm EE targets and executes the first 24, then replans from real feedback. Completion means commands executed, not subtask success. Inspect fresh images afterward."""
        from environments.simulation.robodojo.action_models.vpp2_client import REPLAN_STEPS

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        if self.vla_client is None:
            raise RuntimeError("VPP2 is not connected")
        result = self._run_policy_chunks(
            chunks=chunks,
            actions_per_chunk=REPLAN_STEPS,
            instruction=instruction,
            predict_actions=lambda: self.vla_client.infer(self.env.policy_observation(), instruction),
        )
        result["instruction"] = instruction
        return ToolResult(data=result)

    @tool
    def pi05_act(self, *, instruction: Annotated[str, Field(min_length=1)], chunks: Annotated[int, Field(ge=1)] = 1) -> ToolResult:
        """Execute an instruction with Pi0.5. Each chunk predicts 50 absolute dual-arm joint targets and executes the first 10, then replans from fresh observations. Completion means commands executed; inspect images to assess task progress."""
        from environments.simulation.robodojo.action_models.pi05_client import executed_actions_per_chunk

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        if self.vla_client is None:
            raise RuntimeError("Pi0.5 is not connected")
        result = self._run_policy_chunks(
            chunks=chunks,
            actions_per_chunk=executed_actions_per_chunk,
            instruction=instruction,
            predict_actions=lambda: self.vla_client.infer(self.env.get_obs(), instruction),
        )
        result["instruction"] = instruction
        return ToolResult(data=result)

    @tool
    def awomo05_act(self, *, chunks: Annotated[int, Field(ge=1)] = 1) -> ToolResult:
        """Execute the official task instruction with Awomo05. Each chunk executes 8 native dual-arm joint targets with per-step feedback, then replans. Completion means commands executed, not task success. Inspect fresh images afterward."""
        from environments.simulation.robodojo.action_models.awomo05_client import REPLAN_STEPS

        if not self._uses_awomo05:
            raise RuntimeError("Awomo05 is not connected")

        def predict_actions():
            try:
                return self.vla_client.get_action()
            except Exception as exception:
                self.env.invalidate_execution()
                raise ExecutionSyncError(f"policy inference uncertain: {exception}") from exception

        result = self._run_policy_chunks(chunks=chunks, actions_per_chunk=REPLAN_STEPS, instruction=self._awomo05_instruction, predict_actions=predict_actions)
        return ToolResult(data=result)

    def _awomo05_execution_event(self, event: dict) -> None:
        """每份已确认观测只处理一次，不维护模型历史。"""
        kind = event["kind"]
        if kind in ("attached", "reset"):
            self._awomo05_origin_step = event["status"]["step"]
            self._awomo05_instruction = validate_instruction(event["observation"]["instruction"])
            # Even a failed reset response may have acquired the remote session.
            self._awomo05_session_active = True
            self.vla_client.reset_session()
            self._observe_awomo05(event["observation"], 0)
        elif kind == "action_feedback" and event["executed_actions"]:
            # Official Awomo deploy.py excludes the terminal observation.
            if not (event["terminated"] or event["truncated"]):
                self._observe_awomo05(event["observation"], event["step_after"] - self._awomo05_origin_step)
        elif kind == "closed":
            self._end_awomo05_episode()

    def _observe_awomo05(self, obs: dict, step: int) -> None:
        self.vla_client.update_obs({**obs, "instruction": self._awomo05_instruction}, step)

    def _end_awomo05_episode(self) -> None:
        if self._awomo05_session_active:
            try:
                self.vla_client.end_episode()
            finally:
                self._awomo05_session_active = False

    @tool
    def move_to(
        self,
        *,
        arm: Literal["left", "right"],
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        quat: Annotated[list[float], Field(min_length=4, max_length=4)] | None = None,
        gripper: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None,
        substeps: Annotated[int, Field(ge=0)] = 25,
    ) -> ToolResult:
        """Plan a world-metre xyz and wxyz orientation. Omitted orientation/opening is held. Use substeps=25 by default; choose only 1, 5, 10 or 25 using the motion guidance. Each executed waypoint consumes one native action step; completion does not guarantee arrival. Sampling can skip detours, and the native planner does not model every scene obstacle."""
        self._check_cancelled()
        if gripper is not None and not 0 <= gripper <= 1:
            raise ValueError("gripper opening must be between 0 and 1")
        if quat is None:
            quat = self.env.get_motion_state()[f"{arm}_eef_pose"][3:]
        planned = self.env.plan_arm_path(arm, [*xyz, *quat])
        self._check_cancelled()
        if planned["status"] != "Success":
            return ToolResult(
                data={
                    "success": False,
                    "completed": False,
                    "requested_steps": 0,
                    "executed_steps": 0,
                    "stop_reason": "plan_failed",
                    "plan_status": planned["status"],
                }
            )
        path = np.asarray(planned["position"], dtype=float)
        if substeps == 1:
            path = path[-1:]
        elif substeps >= 2 and len(path) > substeps:
            path = path[np.linspace(0, len(path) - 1, substeps).astype(int)]
        result = self._execute_action_sequence([{"arm": arm, "arm_qpos": joint_target.tolist(), "gripper": gripper} for joint_target in path])
        result.update(plan_status=planned["status"], waypoints=len(path))
        try:
            final = np.asarray(self.env.get_motion_state()[f"{arm}_eef_pose"][:3])
            result.update(final_eef_xyz=final.tolist(), final_dist_m=float(np.linalg.norm(final - np.asarray(xyz))))
        except Exception as exception:
            result["feedback_error"] = str(exception)
        return ToolResult(data=result)

    @tool
    def rotate_wrist(
        self,
        *,
        arm: Literal["left", "right"],
        delta_yaw_deg: float,
        gripper: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None,
        substeps: Annotated[int, Field(ge=0)] = 25,
    ) -> ToolResult:
        """Rotate the end effector about world Z by a relative angle in degrees. Use the same substeps selection as move_to: 25 by default, or 10, 5 or 1 for progressively smaller adjustments. Inspect the achieved orientation and held object afterward."""
        if not np.isfinite(delta_yaw_deg):
            raise ValueError("delta_yaw_deg must be finite")
        self._check_cancelled()
        pose = self.env.get_motion_state()[f"{arm}_eef_pose"]
        half_yaw = np.deg2rad(delta_yaw_deg) / 2
        quaternion = multiply_wxyz_quaternions([np.cos(half_yaw), 0, 0, np.sin(half_yaw)], pose[3:])
        result = self.move_to(arm=arm, xyz=pose[:3], quat=quaternion.tolist(), gripper=gripper, substeps=substeps)
        result.data["requested_delta_yaw_deg"] = delta_yaw_deg
        return result

    @tool
    def set_gripper(
        self, *, arm: Literal["left", "right"], val: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)], steps: Annotated[int, Field(ge=1)] = 10
    ) -> ToolResult:
        """Move one gripper from measured opening to val (0 closed, 1 open). steps counts gradual native action targets, not physics steps. Other controller targets are retained."""
        self._check_cancelled()
        if not 0 <= val <= 1:
            raise ValueError("gripper opening must be between 0 and 1")
        measured = float(self.env.get_motion_state()[f"{arm}_gripper"])
        if not np.isfinite(measured):
            raise ValueError("measured gripper state is not finite")
        # 实测夹爪可能过冲，只限制插值起点；用户目标仍需通过范围校验。
        current = float(np.clip(measured, 0, 1))
        values = np.linspace(current, val, steps + 1)[1:]
        result = self._execute_action_sequence([{"arm": arm, "gripper": float(opening)} for opening in values])
        try:
            result["gripper_val"] = self.env.get_motion_state()[f"{arm}_gripper"]
        except Exception as exception:
            result["feedback_error"] = str(exception)
        return ToolResult(data=result)

    @tool
    def release(
        self, *, arm: Literal["left", "right"], val: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] = 1.0, steps: Annotated[int, Field(ge=1)] = 10
    ) -> ToolResult:
        """Open one gripper, by default to 1.0 over ten action targets."""
        return self.set_gripper(arm=arm, val=val, steps=steps)

    def reset(self) -> dict:
        """按当前任务、种子和布局重置，保留状态存储。"""
        self._check_cancelled()
        self.env.reset()
        self._last_obs = None
        return {"success": True}

    @tool(readonly=True)
    def finish(self, *, status: str, summary: str) -> ToolResult:
        """Stop the run; the environment, not the requested status, judges task success."""
        try:
            native = self._public_status(self.env.get_status())
        except Exception as exception:
            return ToolResult(data={"_finish": True, "status": "error", "summary": summary, "runtime_error": str(exception)})
        success = native.get("success")
        reported = "success" if success is True else "failure" if status.lower() == "success" else status
        return ToolResult(
            data={
                "_finish": True,
                "status": reported,
                "summary": summary,
                "requested_success": status.lower() == "success",
                "success": success,
                "episode_status": native,
            }
        )
