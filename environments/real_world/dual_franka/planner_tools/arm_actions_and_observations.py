# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""dual_franka 接入，定义此机器人的工具参数、处理函数和观测产物保存方式。"""

from __future__ import annotations
import time
from collections.abc import Callable
from typing import Annotated, Any, Literal
import numpy as np
from pydantic import BeforeValidator, Field
from environments.real_world.dual_franka.robot_observations.record_robot_state import dump_state as dump_state
from environments.real_world.dual_franka.robot_observations.record_robot_state import planner_camera_views
from environments.real_world.dual_franka.robot_observations.record_robot_state import view_env_state as view_env_state
from environments.real_world.franka.planner_tools.arm_actions_and_observations import FrankaPrimitives, coerce_vec3
from harnessvla.tools import ToolResult, tool


def coerce_arm(value: Any) -> str:
    """校验机械臂名称仅为 left 或 right。"""
    arm = str(value).strip().lower()
    if arm not in {"left", "right"}:
        raise ValueError("arm must be exactly 'left' or 'right'")
    return arm


class DualFrankaPrimitives(FrankaPrimitives):
    """提供远程双臂 Franka 的代理控制接口。"""

    def __init__(
        self,
        *,
        env: Any,
        model: Any | None,
        task_description: str,
        check_cancelled: Callable[[], None],
        sam3_client: Any | None = None,
        vla_instruction: str | None = None,
    ) -> None:
        super().__init__(env=env, model=model, task_description=task_description, check_cancelled=check_cancelled)
        self._sam3_client = sam3_client
        self._vla_instruction = vla_instruction or task_description

    @tool
    def move_delta(
        self, arm: Annotated[Literal["left", "right"], BeforeValidator(coerce_arm)], delta_xyz: Annotated[list[float], Field(min_length=3, max_length=3)]
    ) -> ToolResult:
        """Move one Franka TCP by a bounded world-frame xyz delta in meters.

        Args:
            arm: Which arm to command; the other arm is left uncommanded.
        """
        self._check_cancelled()
        data = self.env.move_arm_by_xyz_offset(coerce_arm(arm), coerce_vec3(delta_xyz, name="delta_xyz"))
        return ToolResult(data=data)

    @tool
    def rotate_delta(
        self, arm: Annotated[Literal["left", "right"], BeforeValidator(coerce_arm)], delta_rpy: Annotated[list[float], Field(min_length=3, max_length=3)]
    ) -> ToolResult:
        """Rotate one Franka TCP by a bounded world-frame rpy delta in radians.

        Args:
            arm: Which arm to command; the other arm is left uncommanded.
        """
        self._check_cancelled()
        data = self.env.rotate_arm_by_rpy_offset(coerce_arm(arm), coerce_vec3(delta_rpy, name="delta_rpy"))
        return ToolResult(data=data)

    @tool
    def open_gripper(self, arm: Annotated[Literal["left", "right"], BeforeValidator(coerce_arm)]) -> ToolResult:
        """Open one Franka gripper and wait for the command to settle.

        Args:
            arm: Which arm to command; the other arm is left uncommanded.
        """
        self._check_cancelled()
        data = self.env.set_gripper_open(coerce_arm(arm), open=True)
        return ToolResult(data=data)

    @tool
    def close_gripper(self, arm: Annotated[Literal["left", "right"], BeforeValidator(coerce_arm)]) -> ToolResult:
        """Close one Franka gripper and wait for the command to settle.

        Args:
            arm: Which arm to command; the other arm is left uncommanded.
        """
        self._check_cancelled()
        data = self.env.set_gripper_open(coerce_arm(arm), open=False)
        return ToolResult(data=data)

    @tool
    def recover_joint_posture(
        self,
        reason: Annotated[str, Field(json_schema_extra={"default": ""})] = "",
        return_to_start: Annotated[bool, Field(json_schema_extra={"default": True})] = True,
    ) -> ToolResult:
        """Reset both arms to their healthy configured joint posture while preserving each gripper's open/closed state. Closed grippers are re-commanded before/after the joint reset so held objects stay clamped, then both TCPs return near their prior poses."""
        self._check_cancelled()
        data = self.env.recover_joint_posture(reason=str(reason), return_to_start=bool(return_to_start))
        return ToolResult(data=data)

    @tool(readonly=True)
    def describe_dual_franka_setup(self) -> ToolResult:
        """Read the dual-Franka runtime conventions, camera aliases, VLA policy conditioning text, semantic stop rules, and available primitive names before acting. This is read-only."""
        from environments.real_world.dual_franka.planner_tools.planner_tool_registration import DualFrankaToolkit

        metadata = self.env.meta
        observation_policy = planner_camera_views(metadata)
        return ToolResult(
            data={
                "ok": True,
                "phase": "strict",
                "reset_policy": "No automatic reset. Before motion, call request_scene_reset to obtain operator confirmation and reset robot posture.",
                "coordinate_frame": "right_base",
                "camera_aliases": metadata.get("observation_camera_map", {}),
                "projection_views": metadata.get("projection_views", {}),
                "agent_observation": observation_policy,
                "vla": {
                    "policy_instruction": self._vla_instruction,
                    "num_action_chunks": 20,
                    "action_dim": 20,
                    "num_images_in_input": 3,
                    "external_localization_views_in_policy_input": False,
                    "agent_visible_images": observation_policy["inline_cameras"],
                    "auxiliary_artifact_images": observation_policy["auxiliary_cameras"],
                    "skill_stop_rules": {
                        "enabled": True,
                        "grasp_lift_m": 0.15,
                        "place_lift_m": 0.1,
                        "handoff_release_delay_s": 1.5,
                        "min_steps_after_gripper_event": 2,
                    },
                },
                "sam3": {
                    "tool": "segment",
                    "status": "optional; returns an error and falls back to manual camera projection when no SAM3 client is configured",
                    "usage": "Use text prompt or one [row, col] positive camera point, then inspect the returned mask overlay before trusting point_xyz. SAM3 text grounding is phrase-sensitive; if a prompt returns a very low score, retry a shorter/rephrased prompt or point prompt rather than lowering min_score blindly.",
                },
                "available_primitives": [tool.name for tool in DualFrankaToolkit.declared_tools()],
                "operator_guidance": "Named VLA semantic boundaries are segment boundaries, not proof of physical success. Verify images, gripper widths/open flags, joint_health, and projection evidence after every action. recover_joint_posture re-commands and preserves each gripper's open/closed state; inspect its gripper_preserved result before continuing.",
            }
        )

    def run_named_vla_skill(self, *, skill_name: str, boundary: str, prompt: str, max_chunks: int = 20) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError(f"{skill_name} requires --am-endpoint")
        requested_prompt = str(prompt).strip()
        if not requested_prompt:
            raise ValueError("prompt must be non-empty")
        # Task configuration owns policy conditioning; retain planner intent in logs.
        effective_prompt = self._vla_instruction
        if not 1 <= int(max_chunks) <= 20:
            raise ValueError("max_chunks must be between 1 and 20")

        robot_state = self.env.get_robot_state()
        start_state = robot_state
        previous_left_open = bool(robot_state["left_arm"]["gripper_open"])
        previous_right_open = bool(robot_state["right_arm"]["gripper_open"])
        event_z: float | None = None
        event_time: float | None = None
        steps_after_event = 0
        chunks_executed = 0
        steps_executed = 0
        event_step: int | None = None
        boundary_reached = False
        terminated = False
        truncated = False
        action_count = 0
        action_min: np.ndarray | None = None
        action_max: np.ndarray | None = None
        action_sum: np.ndarray | None = None
        first_action: list[float] | None = None
        first_policy_state: list[float] | None = None
        first_policy_state_shape: list[int] | None = None
        started_at = time.perf_counter()

        for _ in range(int(max_chunks)):
            self._check_cancelled()
            observation = dict(self.env.get_observation())
            if first_policy_state is None:
                obs_states = np.asarray(observation.get("states"), dtype=np.float32)
                first_policy_state_shape = list(obs_states.shape)
                first_policy_state = np.round(obs_states.reshape(-1)[:20], 5).astype(float).tolist()
            observation["task_descriptions"] = effective_prompt
            actions = np.asarray(self.model.predict(observation, options={"mode": "eval"}), dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 20:
                raise RuntimeError(f"{skill_name} expected [chunk, 20] actions, got {actions.shape}")
            if not np.isfinite(actions).all():
                raise RuntimeError(f"{skill_name} received non-finite VLA actions")
            chunks_executed += 1
            if first_action is None:
                first_action = np.round(actions[0], 5).astype(float).tolist()
            if action_count == 0:
                action_min = actions.min(axis=0)
                action_max = actions.max(axis=0)
                action_sum = actions.sum(axis=0)
            else:
                action_min = np.minimum(action_min, actions.min(axis=0))
                action_max = np.maximum(action_max, actions.max(axis=0))
                action_sum = action_sum + actions.sum(axis=0)
            action_count += int(actions.shape[0])

            for action in actions:
                self._check_cancelled()
                result = self.env.chunk_step(action[None, :])
                steps_executed += 1
                terminated = terminated or bool(result.get("terminated"))
                truncated = truncated or bool(result.get("truncated"))
                robot_state = self.env.get_robot_state()
                left = robot_state["left_arm"]
                right = robot_state["right_arm"]
                left_open = bool(left["gripper_open"])
                right_open = bool(right["gripper_open"])

                if boundary == "grasp":
                    if event_z is None and previous_right_open and not right_open:
                        event_z = float(right["tcp_pose"][2])
                        event_step = steps_executed
                        steps_after_event = 0
                    elif event_z is not None:
                        steps_after_event += 1
                        boundary_reached = not right_open and steps_after_event >= 2 and float(right["tcp_pose"][2]) - event_z >= 0.15
                elif boundary == "handoff":
                    if event_time is None and not previous_right_open and right_open:
                        event_time = time.monotonic()
                        event_step = steps_executed
                        steps_after_event = 0
                    elif event_time is not None:
                        steps_after_event += 1
                        boundary_reached = right_open and steps_after_event >= 2 and time.monotonic() - event_time >= 1.5
                elif boundary == "place":
                    if event_z is None and not previous_left_open and left_open:
                        event_z = float(left["tcp_pose"][2])
                        event_step = steps_executed
                        steps_after_event = 0
                    elif event_z is not None:
                        steps_after_event += 1
                        boundary_reached = left_open and steps_after_event >= 2 and float(left["tcp_pose"][2]) - event_z >= 0.10
                else:  # pragma: no cover - internal programming guard
                    raise ValueError(f"unknown VLA skill boundary: {boundary}")

                previous_left_open = left_open
                previous_right_open = right_open
                if boundary_reached or terminated or truncated:
                    break
            if boundary_reached or terminated or truncated:
                break

        stop_rule: dict[str, Any] = {
            "phase": boundary,
            "skill_name": skill_name,
            "step_count": steps_executed,
            "event_step": event_step,
            "success_claim": False,
        }
        if boundary == "grasp":
            stop_rule.update({
                "condition": "right_gripper_closed_then_lifted",
                "right_close_step": event_step,
                "right_close_z": event_z,
                "right_current_z": float(robot_state["right_arm"]["tcp_pose"][2]),
                "lift_m": (float(robot_state["right_arm"]["tcp_pose"][2]) - event_z if event_z is not None else None),
                "threshold_m": 0.15,
            })
        elif boundary == "handoff":
            stop_rule.update({
                "condition": "right_gripper_opened_then_delay",
                "right_open_step": event_step,
                "elapsed_after_open_s": (time.monotonic() - event_time if event_time is not None else None),
                "delay_s": 1.5,
                "right_current_open": bool(robot_state["right_arm"]["gripper_open"]),
            })
        elif boundary == "place":
            stop_rule.update({
                "condition": "left_gripper_opened_then_lifted",
                "left_open_step": event_step,
                "left_open_z": event_z,
                "left_current_z": float(robot_state["left_arm"]["tcp_pose"][2]),
                "lift_m": (float(robot_state["left_arm"]["tcp_pose"][2]) - event_z if event_z is not None else None),
                "threshold_m": 0.10,
            })

        action_summary: dict[str, Any] = {"count": action_count, "shape": [action_count, 20], "finite": True}
        if action_count and action_min is not None and action_max is not None:
            action_summary.update({
                "min": np.round(action_min, 5).astype(float).tolist(),
                "max": np.round(action_max, 5).astype(float).tolist(),
                "mean": np.round(action_sum / action_count, 5).astype(float).tolist(),
                "first_action": first_action,
                "first_policy_state_shape": first_policy_state_shape,
                "first_policy_state": first_policy_state,
            })

        return {
            "ok": boundary_reached and not (terminated or truncated),
            "skill_name": skill_name,
            "boundary": boundary,
            "requested_prompt": requested_prompt,
            "effective_policy_prompt": effective_prompt,
            "prompt_overridden": requested_prompt != effective_prompt,
            "boundary_reached": boundary_reached,
            "chunks_executed": chunks_executed,
            "steps_executed": steps_executed,
            "terminated": terminated,
            "truncated": truncated,
            "stop_rule": stop_rule,
            "action_summary": action_summary,
            "elapsed_s": time.perf_counter() - started_at,
            "vla_start_robot_state": start_state,
            "robot_state": robot_state,
        }

    @tool
    def vla_right_grasp(self, prompt: str, max_chunks: Annotated[int, Field(ge=1, le=20, json_schema_extra={"default": 20})] = 20) -> ToolResult:
        """Run the learned right-grasp VLA segment. The active task prompt decides which object is currently allowed; this tool only defines the capability boundary: right gripper closes and the right TCP lifts.

        Args:
            prompt: Planner-facing segment intent. This is recorded in the tool result; the current live clean-desk checkpoint still receives its fixed training instruction during policy inference.
        """
        data = self.run_named_vla_skill(skill_name="vla_right_grasp", boundary="grasp", prompt=prompt, max_chunks=max_chunks)
        return ToolResult(data=data)

    @tool
    def vla_handoff(self, prompt: str, max_chunks: Annotated[int, Field(ge=1, le=20, json_schema_extra={"default": 20})] = 20) -> ToolResult:
        """Run the learned bimanual handoff VLA segment. The capability boundary is right-gripper release followed by the configured settle delay; do not rule-base pre-position either arm for it.

        Args:
            prompt: Planner-facing segment intent. This is recorded in the tool result; the current live clean-desk checkpoint still receives its fixed training instruction during policy inference.
        """
        data = self.run_named_vla_skill(skill_name="vla_handoff", boundary="handoff", prompt=prompt, max_chunks=max_chunks)
        return ToolResult(data=data)

    @tool
    def vla_left_place(self, prompt: str, max_chunks: Annotated[int, Field(ge=1, le=20, json_schema_extra={"default": 20})] = 20) -> ToolResult:
        """Run the learned left-placement VLA segment. The active task decides the destination; this tool only defines the capability boundary: left gripper opens and the left TCP lifts.

        Args:
            prompt: Planner-facing segment intent. This is recorded in the tool result; the current live clean-desk checkpoint still receives its fixed training instruction during policy inference.
        """
        data = self.run_named_vla_skill(skill_name="vla_left_place", boundary="place", prompt=prompt, max_chunks=max_chunks)
        return ToolResult(data=data)
