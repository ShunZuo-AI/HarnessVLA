# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""在公开 EFE 客户端之上实现高层技能及动作参数校验。"""

from __future__ import annotations
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any
import numpy as np
from pydantic import Field
from environments.simulation.efe.planner_tools.arm_actions_and_observations import proprio_map
from environments.simulation.efe.robot_connection_and_control.robot_command_client import EfeEnvClient
from harnessvla.tools import ToolResult, tool

joint_action = "joint_position"
GRIPPER = "gripper"
SKILL_NAMES = ("move_to_pose", "set_gripper")
# A skill chunk stays short so the loop can re-read proprioception often. The
# service spec decides the real bound; this is only the preferred duration.
preferred_chunk_s = 0.2
# The protocol also caps the row spacing, independent of the task.
protocol_max_dt_s = 0.5
# The gripper travel is small, so a Cartesian tolerance would accept almost any
# opening. Ten percent of the declared travel keeps the check meaningful.
gripper_tolerance_fraction = 0.1
gripper_tolerance_floor_m = 0.002
orientation_tolerance_rad = 0.05


def chunk_duration(spec: dict[str, Any], chunk_s: float | None = None) -> float:
    """计算服务可接受的动作块时长，无效时抛出错误。"""
    control_hz = float(spec["control_hz"])
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError(f"control_hz must be positive, got {control_hz}")
    period = 1.0 / control_hz
    max_chunk_s = float(spec["max_chunk_s"])
    if chunk_s is not None:
        value = float(chunk_s)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"chunk_s must be positive and finite, got {chunk_s}")
        periods = value / period
        if abs(periods - round(periods)) > 1e-6:
            raise ValueError(f"chunk_s must be a whole multiple of the {period:.4f} s control period, got {value}")
        if value > min(protocol_max_dt_s, max_chunk_s) + 1e-9:
            raise ValueError(f"chunk_s must be at most {min(protocol_max_dt_s, max_chunk_s):.4f} s for this task, got {value}")
        return value
    periods = int(math.floor(min(preferred_chunk_s, max_chunk_s) / period + 1e-9))
    if periods < 1 and period <= max_chunk_s + 1e-9:
        # A slow robot's single control step is longer than the preferred
        # chunk; one step is still legal and keeps the skills available.
        periods = 1
    if periods < 1:
        raise ValueError(f"A {period:.4f} s control period does not fit in max_chunk_s={max_chunk_s}")
    duration = periods / control_hz
    if duration > protocol_max_dt_s + 1e-9:
        # A slow robot's single control period can exceed the row-spacing cap
        # that every action type shares. No legal chunk exists in that case.
        raise ValueError(f"A single {duration:.4f} s control period exceeds the {protocol_max_dt_s} s row-spacing limit")
    return duration


def gripper_bounds(spec: dict[str, Any]) -> tuple[float | None, float | None]:
    """返回已声明的夹爪行程，允许缺少边界。"""
    limits = (spec.get("action_types", {}).get(joint_action) or {}).get("limits") or {}
    bounds = limits.get(GRIPPER)
    if not bounds or len(bounds) != 2:
        return None, None
    low = None if bounds[0] is None else float(bounds[0])
    high = None if bounds[1] is None else float(bounds[1])
    return low, high


def proprio_joint(proprio: dict[str, float], name: str) -> float:
    """兼容关节名称差异读取本体状态。"""
    bare = name.removeprefix("q_")
    for candidate in (name, bare, f"q_{bare}"):
        if candidate in proprio:
            return proprio[candidate]
    raise ValueError(f"Proprioception has no joint {name!r}")


def unit_quaternion(values: Any, *, name: str) -> np.ndarray:
    """校验并归一化 wxyz 四元数。"""
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError(f"{name} must be four finite values in wxyz order")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"{name} must not be the zero quaternion")
    return quaternion / norm


def quaternion_error_rad(first: Any, second: Any) -> float:
    """返回两个 wxyz 四元数的最短夹角。"""
    first_q = unit_quaternion(first, name="Current orientation")
    second_q = unit_quaternion(second, name="Target orientation")
    cosine = float(np.clip(abs(np.dot(first_q, second_q)), 0.0, 1.0))
    return 2.0 * math.acos(cosine)


def default_gripper_opening(spec: dict[str, Any]) -> float:
    """返回已声明行程的中点，未声明时返回零。"""
    low, high = gripper_bounds(spec)
    if low is None or high is None:
        return 0.0
    return (low + high) / 2


def gripper_tolerance(spec: dict[str, Any]) -> float:
    """根据夹爪行程返回米制开度容差。"""
    low, high = gripper_bounds(spec)
    if low is None or high is None:
        # Without declared limits, keep a value that is small against the
        # gripper travel of every standard task seen so far.
        return gripper_tolerance_floor_m
    return max(gripper_tolerance_floor_m, gripper_tolerance_fraction * abs(high - low))


def joint_layout(spec: dict[str, Any]) -> tuple[list[str], list[str]]:
    """返回运动学关节顺序及对应动作列。"""
    kinematics = spec.get("kinematics") or {}
    joint_names = list(kinematics.get("joint_names") or [])
    action = (spec.get("action_types") or {}).get(joint_action)
    if not joint_names or action is None:
        raise ValueError(f"move_to_pose needs kinematics joint names and a {joint_action!r} action")
    layout = list(action["layout"])
    # The kinematics and the action layout may spell the same joint with or
    # without the ``q_`` prefix, so compare the bare joint names.
    columns = [name.removeprefix("q_") for name in joint_names]
    leading = [name.removeprefix("q_") for name in layout[: len(columns)]]
    if leading != columns:
        raise ValueError(f"move_to_pose needs joint_position columns in kinematics order; got {layout} for joints {joint_names}")
    if layout[len(columns) :] != [GRIPPER]:
        raise ValueError(f"move_to_pose needs one trailing {GRIPPER!r} column; got {layout}")
    return joint_names, layout


@dataclass(frozen=True)
class SkillParameters:
    """保存高层技能使用的服务配置。"""

    chunk_s: float
    gripper_tolerance_m: float
    joint_names: tuple[str, ...]
    tcp: str


def skill_parameters(spec: dict[str, Any], chunk_s: float | None = None) -> SkillParameters:
    """读取技能所需配置，不兼容时抛出错误。"""
    joint_names, _ = joint_layout(spec)
    kinematics = spec.get("kinematics") or {}
    tcp_frames = [str(frame) for frame in kinematics.get("tcp_frames") or []]
    if not tcp_frames:
        raise ValueError("The task exposes no tool frame")
    # ``ik`` only accepts frames the service lists as targets, and the skill
    # reads the tool pose back from proprioception, so both must name the frame.
    ik_targets = set(kinematics.get("ik_targets") or [])
    tcp = next((frame for frame in tcp_frames if frame in ik_targets), None)
    if tcp is None:
        raise ValueError(f"move_to_pose needs a tool frame the service solves IK for; tcp_frames={tcp_frames}, ik_targets={sorted(ik_targets)}")
    validate_proprio_layout(spec, tcp, joint_names)
    return SkillParameters(chunk_s=chunk_duration(spec, chunk_s), gripper_tolerance_m=gripper_tolerance(spec), joint_names=tuple(joint_names), tcp=tcp)


def validate_proprio_layout(spec: dict[str, Any], tcp: str, joint_names: list[str]) -> None:
    """本体状态缺少技能所需字段时拒绝任务。"""
    layout = spec.get("proprio_layout")
    if not layout:
        # A response may carry its own layout, so an absent spec layout does not
        # prove the columns are missing. Leave that check to the first read.
        return
    columns = {str(name) for name in layout}
    missing = [f"{tcp}_{axis}" for axis in ("x", "y", "z", "qw", "qx", "qy", "qz") if f"{tcp}_{axis}" not in columns]
    bare = {name.removeprefix("q_") for name in columns}
    missing += [name for name in joint_names if name.removeprefix("q_") not in bare]
    if missing:
        raise ValueError(f"move_to_pose needs proprioception columns the task does not declare: {sorted(set(missing))}")


class EfeSkills:
    """为单个 EFE 回合提供高层技能。"""

    skill_names = SKILL_NAMES

    @staticmethod
    def unavailable_reason(spec: dict[str, Any]) -> str | None:
        """返回技能不支持当前任务的原因，支持时为 None。"""
        try:
            skill_parameters(spec)
        except ValueError as exception:
            return str(exception)
        return None

    def __init__(
        self, *, client: EfeEnvClient, check_cancelled: Callable[[], None], tolerance_m: float = 0.01, max_step_m: float = 0.02, chunk_s: float | None = None
    ) -> None:
        if tolerance_m <= 0 or max_step_m <= 0:
            raise ValueError("tolerance_m and max_step_m must be positive")
        parameters = skill_parameters(client.spec, chunk_s)
        self.client = client
        self._check_cancelled = check_cancelled
        self.tolerance_m = tolerance_m
        self.max_step_m = max_step_m
        self.chunk_s = parameters.chunk_s
        self.gripper_tolerance_m = parameters.gripper_tolerance_m
        self._joint_names = list(parameters.joint_names)
        self.tcp = parameters.tcp

    @tool
    def move_to_pose(
        self,
        x: float,
        y: float,
        z: float,
        orientation_wxyz: Annotated[
            list[float] | None,
            Field(min_length=4, max_length=4, description="Target world orientation [qw, qx, qy, qz]; omit to keep the current orientation."),
        ] = None,
        gripper: float | None = None,
        max_iterations: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> ToolResult:
        """Move the tool frame to a world position and optional orientation.

        Args:
            x: Target world x in metres.
            y: Target world y in metres.
            z: Target world z in metres.
            orientation_wxyz: Target world quaternion [qw, qx, qy, qz].
                Default: keep the current orientation.
            gripper: Finger opening in metres. Default: keep the current command.
            max_iterations: Bounded correction steps.
        """
        target_orientation = None if orientation_wxyz is None else unit_quaternion(orientation_wxyz, name="Target orientation")
        target = np.asarray([x, y, z], dtype=np.float64)
        if not np.isfinite(target).all():
            raise ValueError(f"Target must be finite, got {target.tolist()}")
        submit_calls = 0
        control_steps = 0
        position = None
        current_orientation: np.ndarray | None = None
        position_error: np.ndarray | None = None
        orientation_error: float | None = None
        for iteration in range(1, int(max_iterations) + 1):
            self._check_cancelled()
            if self.client.done:
                break
            current = self._current_state()
            position = current["position"]
            current_orientation = unit_quaternion(current["orientation"], name="Current orientation")
            if target_orientation is None:
                # Capture the initial orientation once, then hold it during the
                # positional move.
                target_orientation = current_orientation
            position_error = target - position
            distance = float(np.linalg.norm(position_error))
            orientation_error = quaternion_error_rad(current_orientation, target_orientation)
            if distance <= self.tolerance_m and orientation_error <= orientation_tolerance_rad:
                # 即使已到达目标位置，也执行请求的夹爪开度。
                if gripper is not None and not self._gripper_reached(float(gripper), current["gripper"]):
                    row = [*current["joints"], float(gripper)]
                    result = self.client.submit(joint_action, [row], dt=self.chunk_s)
                    submit_calls += 1
                    control_steps += int(result.meta.get("control_steps_chunk") or 0)
                break
            step = position_error * min(1.0, self.max_step_m / distance) if distance > 0 else np.zeros(3, dtype=np.float64)
            pose = [*(position + step), *target_orientation]
            solution = self.client.ik({self.tcp: pose}, seed=current["joints"])
            if not solution.get("ok"):
                detail = solution.get("error") or solution
                return ToolResult(
                    data={
                        "error": f"IK did not converge for {pose[:3]}: {detail}",
                        "tcp": self.tcp,
                        "target": target.tolist(),
                        "target_orientation_wxyz": target_orientation.tolist(),
                        "position": position.tolist(),
                        "position_error_m": distance,
                        "iterations": iteration - 1,
                    }
                )
            target_error = (solution.get("error") or {}).get(self.tcp) or {}
            ik_position_error = target_error.get("pos_m")
            if ik_position_error is not None and float(ik_position_error) > self.tolerance_m:
                return ToolResult(
                    data={
                        "error": (f"Target is outside the reachable workspace: IK error {float(ik_position_error):.4f} m"),
                        "tcp": self.tcp,
                        "target": target.tolist(),
                        "ik_error": target_error,
                        "iterations": iteration - 1,
                    }
                )
            ik_orientation_error = target_error.get("rot_rad")
            if ik_orientation_error is not None and float(ik_orientation_error) > orientation_tolerance_rad:
                return ToolResult(
                    data={
                        "error": (f"Target orientation is outside the reachable workspace: IK error {float(ik_orientation_error):.4f} rad"),
                        "tcp": self.tcp,
                        "target": target.tolist(),
                        "target_orientation_wxyz": target_orientation.tolist(),
                        "ik_error": target_error,
                        "iterations": iteration - 1,
                    }
                )
            joints = np.asarray(solution["q"], dtype=np.float64)
            if joints.shape != (len(self._joint_names),) or not np.isfinite(joints).all():
                raise ValueError(f"IK returned an unusable solution: {solution['q']}")
            opening = current["gripper"] if gripper is None else float(gripper)
            row = [*joints.tolist(), opening]
            result = self.client.submit(joint_action, [row], dt=self.chunk_s)
            submit_calls += 1
            control_steps += int(result.meta.get("control_steps_chunk") or 0)
        if self.client.last_meta.get("proprio"):
            current = self._state_from_meta(self.client.last_meta)
            position = current["position"]
            current_orientation = unit_quaternion(current["orientation"], name="Current orientation")
            position_error = target - position
            if target_orientation is None:
                target_orientation = current_orientation
            orientation_error = quaternion_error_rad(current_orientation, target_orientation)
        if position is None:
            if self.client.done:
                # 回合已结束时直接返回结束状态，不再请求被服务拒绝的观测。
                ended_in_success = "success" in (self.client.done_reason or "").lower()
                end_data: dict[str, Any] = {
                    "ok": ended_in_success,
                    "tcp": self.tcp,
                    "target": target.tolist(),
                    "target_orientation_wxyz": (None if target_orientation is None else target_orientation.tolist()),
                    "submit_calls": submit_calls,
                    "control_steps": control_steps,
                    "done": True,
                    "reason": self.client.done_reason,
                }
                if not ended_in_success:
                    end_data["error"] = f"The episode ended before the position could be measured ({self.client.done_reason or 'no reason reported'})"
                return ToolResult(data=end_data)
            current = self._current_state()
            position = current["position"]
            current_orientation = unit_quaternion(current["orientation"], name="Current orientation")
            position_error = target - position
            if target_orientation is None:
                target_orientation = current_orientation
            orientation_error = quaternion_error_rad(current_orientation, target_orientation)
        # 动作过程中回合成功结束，也视为执行成功。
        distance = float(np.linalg.norm(position_error))
        within_position_tolerance = distance <= self.tolerance_m
        within_orientation_tolerance = orientation_error is not None and orientation_error <= orientation_tolerance_rad
        ended_in_success = self.client.done and "success" in (self.client.done_reason or "").lower()
        data: dict[str, Any] = {
            "ok": (within_position_tolerance and within_orientation_tolerance) or ended_in_success,
            "tcp": self.tcp,
            "target": target.tolist(),
            "target_orientation_wxyz": target_orientation.tolist(),
            "position": position.tolist(),
            "orientation_wxyz": current_orientation.tolist(),
            "position_error_m": distance,
            "orientation_error_rad": orientation_error,
            "tolerance_m": self.tolerance_m,
            "orientation_tolerance_rad": orientation_tolerance_rad,
            "submit_calls": submit_calls,
            "control_steps": control_steps,
            "done": self.client.done,
            "reason": self.client.done_reason,
        }
        if not within_position_tolerance or not within_orientation_tolerance:
            data["note"] = f"the move stopped {distance:.4f} m and {orientation_error or 0.0:.4f} rad from the target pose" + (
                " after the episode succeeded" if ended_in_success else ""
            )
        if not data["ok"]:
            data["error"] = f"Move stopped {distance:.4f} m and {orientation_error or 0.0:.4f} rad from the target pose after {submit_calls} chunks"
        return ToolResult(data=data)

    @tool
    def set_gripper(self, opening: float) -> ToolResult:
        """Set finger opening in metres while holding arm pose.
        Read proprioception afterwards to confirm the actual opening.

        Args:
            opening: Target finger opening in metres, within the service limits.
        """
        self._check_cancelled()
        opening = float(opening)
        if not math.isfinite(opening):
            raise ValueError(f"Gripper opening must be finite, got {opening}")
        if self.client.done:
            return ToolResult(
                data={
                    "ok": False,
                    "error": (f"The episode ended before the gripper could move ({self.client.done_reason or 'no reason reported'})"),
                    "done": True,
                    "reason": self.client.done_reason,
                }
            )
        current = self._current_state()
        row = [*current["joints"], opening]
        result = self.client.submit(joint_action, [row], dt=self.chunk_s)
        metadata = result.meta
        measured = None
        if metadata.get("proprio"):
            proprio = proprio_map(self.client.spec, metadata["proprio"])
            measured = proprio.get("gripper_opening")
        if measured is None and not self.client.done:
            # The service may end a chunk without echoing proprioception; read
            # the opening back instead of reporting an unverified grasp as done.
            observed = self.client.observe(video="none").meta.get("proprio") or {}
            measured = proprio_map(self.client.spec, observed).get("gripper_opening")
        ended_in_success = self.client.done and "success" in (self.client.done_reason or "").lower()
        ok = ended_in_success or (measured is not None and self._gripper_reached(opening, float(measured)))
        data: dict[str, Any] = {
            "ok": ok,
            "command_m": opening,
            "opening_m": measured,
            "tolerance_m": self.gripper_tolerance_m,
            "submit_calls": 1,
            "control_steps": int(metadata.get("control_steps_chunk") or 0),
            "done": self.client.done,
            "reason": self.client.done_reason,
        }
        if not ok:
            if measured is None:
                data["error"] = (
                    f"The episode ended before the gripper opening could be measured ({self.client.done_reason or 'no reason reported'})"
                    if self.client.done
                    else "The service reported no gripper opening after the command"
                )
            else:
                data["error"] = f"Gripper reached {float(measured):.4f} m, {opening:.4f} m commanded (tolerance {self.gripper_tolerance_m:.4f} m)"
        return ToolResult(data=data)

    def _gripper_reached(self, target: float, measured: float) -> bool:
        """判断实测夹爪开度是否达到目标容差。"""
        return abs(float(measured) - float(target)) <= self.gripper_tolerance_m

    def _current_state(self) -> dict[str, Any]:
        """读取工具位置、方向、关节和夹爪命令。"""
        return self._state_from_meta(self.client.observe(video="none").meta)

    def _state_from_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        """将公开本体状态转换为技能输入。"""
        proprio = proprio_map(self.client.spec, meta.get("proprio") or {})
        try:
            position = np.asarray([proprio[f"{self.tcp}_{axis}"] for axis in ("x", "y", "z")], dtype=np.float64)
            orientation = [proprio[f"{self.tcp}_{axis}"] for axis in ("qw", "qx", "qy", "qz")]
        except KeyError as exception:
            raise ValueError(f"Proprioception has no pose for tool frame {self.tcp!r}: {exception}") from exception
        # 兼容运动学与状态布局中关节名称的 q_ 前缀差异。
        joints = [proprio_joint(proprio, name) for name in self._joint_names]
        gripper = proprio.get("cmd_gripper", proprio.get("gripper_opening"))
        if gripper is None:
            # A task that declares no gripper travel has no midpoint to fall
            # back to; keep the current command at the neutral opening.
            gripper = default_gripper_opening(self.client.spec)
        if not math.isfinite(gripper):
            raise ValueError("Proprioception reports a non-finite gripper command")
        return {"position": position, "orientation": orientation, "joints": joints, "gripper": float(gripper)}
