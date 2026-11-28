# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""通过 RLinf 双臂 YAM 对象连接两台 follower 机械臂。"""

from __future__ import annotations
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import numpy as np
from harnessvla.utils.run_logging import get_logger

_LOGGER = get_logger(__name__)
SIDES = ("left", "right")
arm_joints = np.array([*range(6), *range(7, 13)])


class YamMoveCancelled(RuntimeError):
    """表示运动已取消，但机械臂保持连接和当前位置。"""


@dataclass(frozen=True)
class YamFollowerState:
    """保存单臂六关节弧度值及夹爪开度。"""

    qpos: np.ndarray
    timestamp_s: float


@dataclass(frozen=True)
class YamPairState:
    """保存左右机械臂反馈。"""

    left: YamFollowerState
    right: YamFollowerState

    def as_vector(self) -> np.ndarray:
        """按左臂、右臂顺序返回 14 维关节位置。"""
        return np.concatenate([self.left.qpos, self.right.qpos])


@dataclass(frozen=True)
class YamCommandResult:
    """记录请求、实际发送的 14 维目标及拒绝原因。"""

    requested: np.ndarray
    accepted: np.ndarray
    clipped: bool = False
    rejection_reason: str | None = None


def _qpos14(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (14,):
        raise ValueError(f"YAM {name} must be 14-D, got shape {array.shape}")
    return array.copy()


def arm_settings(device: Any) -> dict[str, Any]:
    for name in ("grav_comp_kd", "coulomb_friction"):
        if getattr(device, name, None) is not None:
            raise ValueError(f"The pinned i2rt cannot set YAM {name!r} per follower; leave {device.channel} {name} null")
    return {
        "ee_mass": device.ee_mass,
        "gripper_limits": device.gripper_limits,
        "gravity_comp_factor": device.gravity_comp_factor,
        "use_coulomb_friction": device.use_coulomb_friction,
        "enable_auto_recovery": device.enable_auto_recovery,
    }


def build_follower_pair(left: Any, right: Any, *, joint_lower: Any, joint_upper: Any, step_frequency: float, feedback_timeout_s: float) -> YamFollowerPair:
    """声明双臂 follower，不打开设备。"""
    from harnessvla.robot_runtime import DualYamRobot, YamArm

    models = {(device.arm_type, device.gripper_type) for device in (left, right)}
    if len(models) != 1:
        raise ValueError(f"Both YAM followers must use one arm_type and gripper_type, but got {sorted(models)}")
    ((arm_type, gripper_type),) = models
    robot = DualYamRobot.build(
        left_can_channel=left.channel,
        right_can_channel=right.channel,
        arm_type=arm_type,
        gripper_type=gripper_type,
        left_arm=arm_settings(left),
        right_arm=arm_settings(right),
        feedback_timeout_s=feedback_timeout_s,
    )
    return YamFollowerPair(
        *(robot.child(side).child("arm", YamArm) for side in SIDES), joint_lower=joint_lower, joint_upper=joint_upper, step_frequency=step_frequency
    )


class YamFollowerPair:
    """管理左右 YAM follower。"""

    def __init__(self, left: Any, right: Any, *, joint_lower: Any, joint_upper: Any, step_frequency: float) -> None:
        self._arms = (left, right)
        self._lower = np.asarray(joint_lower, dtype=np.float64).reshape(2, 6)
        self._upper = np.asarray(joint_upper, dtype=np.float64).reshape(2, 6)
        self._step_frequency = float(step_frequency)
        #: The connected arm parts, left first; ``None`` while closed.
        self.followers: tuple[Any, Any] | None = None
        self._closed = False
        self._release_error: BaseException | None = None

    def connect_followers(self) -> None:
        """依次连接左右机械臂并保持各自实测位姿。"""
        if self._closed:
            raise RuntimeError("cannot reconnect closed YAM followers")
        if self.followers is not None:
            return
        opened = []
        try:
            for arm in self._arms:
                try:
                    arm.connect()
                except BaseException as error:
                    # RLinf can discard the handle after a failed startup release.
                    self._release_error = self._release_error or error
                    self._closed = True
                    raise
                opened.append(arm)
            self.followers = self._arms
            self.check_joint_limits()
            self.read_state()
        except BaseException:
            self.followers = None
            self._release(opened)
            raise

    def read_state(self) -> YamPairState:
        """读取双臂状态，拒绝过期或非有限反馈。"""
        states = []
        try:
            for arm in self._require_followers():
                state = arm.get_state()
                states.append(YamFollowerState(qpos=np.concatenate([state.arm_joint_position, state.gripper_position]), timestamp_s=float(state.timestamp)))
        except Exception:
            self.emergency_hold()
            raise
        return YamPairState(*states)

    def command(self, action: Any) -> YamCommandResult:
        """先左后右向双臂发送 14 维目标。"""
        requested = _qpos14(action, "action")
        followers = self._require_followers()
        if not np.all(np.isfinite(requested)):
            return YamCommandResult(requested=requested, accepted=self.hold(), rejection_reason="non_finite_action")
        try:
            self.read_state()
        except Exception:
            self.emergency_hold()
            raise
        accepted = requested.copy()
        accepted[[6, 13]] = np.clip(accepted[[6, 13]], 0.0, 1.0)
        try:
            for arm, target in zip(followers, accepted.reshape(2, 7), strict=True):
                arm.move_joints(target[:6])
                arm.move_gripper(target[6:])
        except Exception:
            self.emergency_hold()
            raise
        return YamCommandResult(requested=requested, accepted=accepted, clipped=not np.array_equal(requested, accepted))

    def move_to_qpos(
        self, target: Any, *, duration_s: float, max_joint_delta: float, tolerance: float, timeout_s: float, cancelled: Callable[[], bool] | None = None
    ) -> np.ndarray:
        """平滑移动至绝对 14 维目标并保持。"""
        target = _qpos14(target, "move target")
        if not np.all(np.isfinite(target)):
            raise ValueError("YAM move target must be finite")
        joints = target.reshape(2, 7)[:, :6]
        if np.any(joints < self._lower) or np.any(joints > self._upper):
            raise ValueError("YAM move target is outside the joint limits")
        if np.any((target[[6, 13]] < 0.0) | (target[[6, 13]] > 1.0)):
            raise ValueError("YAM move gripper targets must be within [0, 1]")
        duration_s, max_joint_delta, tolerance, timeout_s = (float(value) for value in (duration_s, max_joint_delta, tolerance, timeout_s))
        if not np.all(np.isfinite([duration_s, max_joint_delta, tolerance, timeout_s])):
            raise ValueError("YAM move timing and tolerance must be finite")
        if duration_s < 0 or max_joint_delta <= 0 or tolerance <= 0:
            raise ValueError("invalid YAM move timing or tolerance")
        if timeout_s < duration_s:
            raise ValueError("YAM move timeout must be at least its duration")

        start = self.read_state().as_vector()
        demand = np.abs(target[arm_joints] - start[arm_joints]) / max_joint_delta
        # smoothstep's steepest slope is 1.5 times the mean step.
        steps = max(1, int(np.ceil(duration_s * self._step_frequency)), int(np.ceil(1.5 * np.max(demand))))
        period_s = 1.0 / self._step_frequency
        deadline_s = time.monotonic() + timeout_s
        _LOGGER.info("Moving YAM followers over %d steps (%.2fs nominal)", steps, steps * period_s)

        def check_cancelled() -> None:
            if cancelled is not None and cancelled():
                raise YamMoveCancelled("YAM move cancelled; followers remain connected")

        def send(setpoint: np.ndarray) -> None:
            result = self.command(setpoint)
            if result.rejection_reason is not None:
                raise RuntimeError(f"YAM move command rejected: {result.rejection_reason}")

        try:
            for step in range(1, steps + 1):
                progress = step / steps
                interpolation_fraction = progress * progress * (3.0 - 2.0 * progress)
                check_cancelled()
                send(start + interpolation_fraction * (target - start))
                if step < steps:
                    remaining_s = deadline_s - time.monotonic()
                    if remaining_s <= 0:
                        raise TimeoutError("YAM move timed out during interpolation")
                    time.sleep(min(period_s, remaining_s))
            while True:
                max_error = float(np.max(np.abs(target - self.read_state().as_vector())))
                check_cancelled()
                if max_error <= tolerance:
                    held = self.hold()
                    check_cancelled()
                    _LOGGER.info("YAM move target reached (max error %.4f)", max_error)
                    return held
                remaining_s = deadline_s - time.monotonic()
                if remaining_s <= 0:
                    raise TimeoutError(f"YAM move did not converge within {timeout_s:.2f}s (max error {max_error:.4f}, tolerance {tolerance:.4f})")
                check_cancelled()
                send(target)
                time.sleep(min(period_s, remaining_s))
        except Exception:
            self.emergency_hold()
            raise

    def hold(self) -> np.ndarray:
        """在双臂实测位姿保持并返回位置。"""
        try:
            state = self.read_state()
        except Exception:
            self.emergency_hold()
            raise
        error = self._hold_each()
        if error is not None:
            raise error
        return state.as_vector()

    def emergency_hold(self) -> None:
        """保持所有已连接机械臂，失败仅记录日志。"""
        self._hold_each()

    def close(self) -> None:
        """释放双臂连接；释放失败时硬件控制状态未知。"""
        if self._release_error is not None:
            raise RuntimeError("a YAM follower's release state is unknown; its CAN chain may still be open") from self._release_error
        self._closed = True
        followers, self.followers = self.followers, None
        if followers is not None:
            self._release(followers)
        if self._release_error is not None:
            raise RuntimeError(f"failed to release the YAM followers: {self._release_error}") from self._release_error

    def _require_followers(self) -> tuple[Any, Any]:
        if self.followers is None:
            raise RuntimeError("YAM followers are not connected")
        return self.followers

    def check_joint_limits(self) -> None:
        for index, arm in enumerate(self._require_followers()):
            sdk = arm.joint_limits()
            if np.any(self._lower[index] < sdk[:, 0] - 1e-6) or np.any(self._upper[index] > sdk[:, 1] + 1e-6):
                raise ValueError(f"configured YAM {SIDES[index]} joint limits must be within the i2rt limits {sdk.tolist()}")

    def _hold_each(self) -> BaseException | None:
        first_error = None
        for arm in self.followers or ():
            try:
                arm.hold()
            except Exception as error:
                first_error = first_error or error
                _LOGGER.exception("Failed to hold a YAM follower")
        return first_error

    def _release(self, arms: Any) -> None:
        for arm in reversed(tuple(arms)):
            try:
                arm.disconnect()
            except Exception as error:
                self._release_error = self._release_error or error
                _LOGGER.exception("Failed to release a YAM follower")
