# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""HarnessVLA 侧环境客户端，通过 RPC 读取观测、重置和执行动作，维护执行连续性与反馈状态。"""

from __future__ import annotations
from collections import deque
from collections.abc import Callable
from threading import RLock
from typing import Any
import numpy as np
from environments.simulation.robodojo.robot_connection_and_control.read_environment_state import CAMERAS, validate_rgb
from harnessvla.environment_runtime.env_client_base import BaseEnvClient


def validate_receipt(feedback: dict, expected_step: int | None) -> None:
    """按原生计数校验单次服务确认。"""
    before, after, count = (feedback[key] for key in ("step_before", "step_after", "executed_actions"))
    if type(count) is not int or count not in (0, 1):
        raise ValueError("one action RPC must report zero or one executed action")
    if (
        type(before) is not int
        or type(after) is not int
        or (expected_step is not None and before != expected_step)
        or after - before != count
        or feedback["episode_status"]["step"] != after
    ):
        raise ValueError("inconsistent native action acknowledgement")


class ActionRejected(ValueError):
    """表示服务在执行动作前已确认拒绝请求。"""


class ExecutionSyncError(RuntimeError):
    """表示执行不可用或执行状态不确定。"""

    def __init__(self, message, *, feedback=None, execution_uncertain=False):
        super().__init__(message)
        self.feedback = feedback
        self.execution_uncertain = execution_uncertain


class EnvironmentExecutionState:
    """跟踪已确认动作，同步维护模型历史。"""

    def __init__(self):
        self.policy_observer: Callable[[dict[str, Any]], None] | None = None
        self.trusted = False
        self.step: int | None = None
        self.ended = False
        self.paused = False
        self.closed = False

    def lost(self, reason, *, feedback=None, execution_uncertain=False):
        self.trusted = False
        return ExecutionSyncError(reason, feedback=feedback, execution_uncertain=execution_uncertain)

    def notify(self, kind, **payload):
        try:
            if self.policy_observer is not None:
                self.policy_observer(dict(kind=kind, **payload))
        except Exception as exception:
            raise self.lost(f"{kind} delivery failed: {exception}") from exception

    def initialize(self, observation, status, *, reset=False):
        self.trusted = False
        self.step = status["step"]
        if reset:
            self.ended = False
        self.notify("reset" if reset else "attached", observation=observation, status=status)
        self.trusted = True
        self._end_if_needed(status)

    def _end_if_needed(self, status, *, terminated=False, truncated=False):
        terminated = terminated or status.get("success") is True
        truncated = truncated or status["step"] >= status["step_limit"]
        if (terminated or truncated) and not self.ended:
            self.ended = True

    def require_ready(self, *, allow_ended=False):
        if self.closed or self.paused or not self.trusted:
            raise ExecutionSyncError("execution unavailable; resume a pause or explicitly reset an untrusted episode")
        if self.ended and not allow_ended:
            raise ExecutionSyncError("episode ended; explicitly reset before continuing")

    def accept(self, feedback):
        """传递已完成动作计数校验的执行回执。"""
        self.step = feedback["step_after"]
        count = feedback["executed_actions"]
        if count and not isinstance(feedback.get("observation"), dict):
            raise self.lost("executed action has no observation", feedback=feedback)
        self.notify("action_feedback", **feedback)
        self._end_if_needed(feedback["episode_status"], terminated=feedback["terminated"], truncated=feedback["truncated"])


class RoboDojoEnvClient(BaseEnvClient):
    """通过 RPC 访问 RoboDojo 环境和专属观测接口。"""

    def __init__(self, client, *, expected_meta: dict[str, Any], record_vpp2_history: bool = True):
        self._execution = EnvironmentExecutionState()
        self._execution_lock = RLock()
        self.eval_fair = expected_meta.get("mode") == "eval-fair"
        self._rgb_history = deque(maxlen=177) if record_vpp2_history else None
        self._history_valid = False
        self._inference_index = 0
        super().__init__(client, expected_meta=expected_meta, reset_on_connect=expected_meta.get("mode") != "eval-fair")
        if self.eval_fair and record_vpp2_history:
            self._initialize_execution()
            if self._execution.step != 0:
                raise ExecutionSyncError("VPP2 eval-fair attachment requires an environment at step 0")
            self.record_policy_frame(self.last_obs)
            self._history_valid = True

    def record_policy_frame(self, obs: dict) -> None:
        validate_rgb(obs)
        frame = [np.asarray(obs["vision"][camera]["color"]).copy() for camera in CAMERAS]
        if not self._rgb_history:
            self._history_step = 0
            self._rgb_anchor = frame
        else:
            self._history_step += 1
        self._rgb_history.append((self._history_step, frame))

    def reset(self):
        """重置环境，并同步已绑定模型的新回合。"""
        with self._execution_lock:
            monitor = self._execution
            if monitor.closed and monitor.policy_observer is not None:
                raise RuntimeError("cannot reset a closed execution boundary")
            monitor.trusted = False
            monitor.closed = monitor.paused = False
            self._history_valid = False
            if self._rgb_history is not None:
                self._rgb_history.clear()
            self._rgb_anchor = None
            self._inference_index = 0
            try:
                observation = super().reset()
                status = self.get_status()
                if status["step"] != 0:
                    raise RuntimeError("environment advanced after reset")
                monitor.initialize(observation, status, reset=True)
                if self._rgb_history is not None:
                    self.record_policy_frame(observation)
                    self._history_valid = True
            except Exception as exception:
                raise monitor.lost(f"reset failed: {exception}", execution_uncertain=True) from exception
            return observation

    def _accept_feedback(self, obs: dict, count: int, was_valid: bool) -> None:
        if was_valid and count:
            self.record_policy_frame(obs)
        self._history_valid = was_valid
        self.last_obs = obs

    def step(self, flat_action, *, capture: bool = False):
        """执行外部动作并记录已确认观测。"""
        return self._call_action("env.step", kwargs={"flat_action": flat_action}, tuple_result=True, capture=capture)

    def policy_observation(self) -> dict:
        """分配推理索引并采样锚点及间隔历史图像。"""
        if self._rgb_history is None:
            raise RuntimeError("VPP2 history is not enabled for this environment client")
        if not self._history_valid or not self._execution.trusted:
            raise RuntimeError("VPP2 history unavailable; reset the episode before inference")
        frames = dict(self._rgb_history)
        indices = [0, *[max(0, self._history_step - offset) for offset in range(175, -1, -25)]]
        state = self.last_obs["state"]
        ee16 = np.concatenate([
            np.asarray(state[f"{arm}_{field}"], dtype=np.float32).reshape(size)
            for arm in ("left", "right")
            for field, size in (("ee_pose", 7), ("ee_joint_state", 1))
        ])
        payload = {"history": [self._rgb_anchor if index == 0 else frames[index] for index in indices], "state": ee16, "inference_index": self._inference_index}
        self._inference_index += 1
        return payload

    def get_obs(self) -> dict[str, Any]:
        return self._client.call("env.get_obs")

    def accept_observation_step(self, before: int, after: int) -> None:
        """接收稳定观测，允许无策略历史的解析控制。"""
        with self._execution_lock:
            monitor = self._execution
            if before == after and not monitor.trusted and monitor.policy_observer is None:
                # Fresh inspection can resume analytic control. Policy history
                # remains invalid until reset because missed frames are unknown.
                monitor.step = after
                monitor.trusted = True
            if before != after or (monitor.step is not None and after != monitor.step):
                self.invalidate_execution()
                raise ExecutionSyncError("native control advanced during observation capture")

    def get_status(self) -> dict[str, Any]:
        return self._client.call("env.get_status")

    def get_motion_state(self) -> dict[str, Any]:
        return self._client.call("env.get_motion_state")

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return self._client.call("env.plan_arm_path", kwargs={"arm": arm, "target_pose": target_pose}, timeout_s=120)

    def step_joint_update(self, arm: str, arm_qpos: list[float] | None = None, gripper: float | None = None, *, capture: bool = False) -> dict[str, Any]:
        return self._call_action("env.step_joint_update", kwargs={"arm": arm, "arm_qpos": arm_qpos, "gripper": gripper}, capture=capture)

    def get_reward_details(self) -> dict[str, Any]:
        return self._client.call("env.get_reward_details")

    def solve_ik_position(self, arm: str, xyz: list) -> dict[str, Any]:
        return self._client.call("env.solve_ik_position", kwargs={"arm": arm, "xyz": xyz})

    def get_safety_status(self) -> dict[str, Any]:
        return self._client.call("env.get_safety_status")

    def is_success(self) -> bool:
        return bool(self._client.call("env.is_success"))

    def get_score(self) -> float:
        """最终成功检查后读取原生进程得分。"""
        return float(self._client.call("env.get_score"))

    def close(self) -> None:
        try:
            self.end_execution()
        finally:
            try:
                self._client.call("env.close", timeout_s=10)
            except Exception:  # noqa: BLE001
                pass

    def register_policy_observer(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """绑定策略历史同步器并同步初始观测。"""
        with self._execution_lock:
            if self._execution.policy_observer is not None:
                raise RuntimeError("a policy history observer is already registered")
            monitor = self._execution
            if monitor.step is not None:
                if not monitor.trusted:
                    raise ExecutionSyncError("execution unavailable; explicitly reset before attaching")
                monitor.closed = False
                self.require_policy_ready(allow_ended=True)
            monitor.policy_observer = callback
            self._initialize_execution()

    def _initialize_execution(self):
        monitor = self._execution
        try:
            before = self.get_status()
            observation = self.get_obs()
            after = self.get_status()
            self.accept_observation_step(before["step"], after["step"])
            self.last_obs = observation
            monitor.initialize(observation, after)
        except ExecutionSyncError:
            raise
        except Exception as exception:
            raise monitor.lost(f"initial feedback unavailable: {exception}") from exception

    def require_policy_ready(self, *, allow_ended: bool = False) -> None:
        """推理或控制前检查已确认环境状态。"""
        with self._execution_lock:
            monitor = self._execution
            if monitor.step is None:
                self._initialize_execution()
            monitor.require_ready(allow_ended=allow_ended)

    def pause_execution(self) -> None:
        with self._execution_lock:
            monitor = self._execution
            if not monitor.closed:
                monitor.paused = True

    def resume_execution(self) -> None:
        with self._execution_lock:
            self._execution.paused = False

    def end_execution(self) -> None:
        with self._execution_lock:
            monitor = self._execution
            if not monitor.closed:
                monitor.closed = True
                monitor.notify("closed")

    def _call_action(self, method, *, kwargs, tuple_result=False, capture=False):
        with self._execution_lock:
            monitor = self._execution
            if monitor.step is None:
                self._initialize_execution()
            monitor.require_ready()
            kwargs = {**kwargs, "expected_step": monitor.step}
            if capture:
                kwargs["capture"] = True
            was_valid, self._history_valid = self._history_valid, False
            confirmed_feedback = None
            try:
                response = self._client.call(method, kwargs=kwargs, timeout_s=self.rpc_timeouts_s["env.step"])
                result = response["result"] if capture else response
                if tuple_result:
                    observation, _, _, info = result
                    feedback = {**info, "episode_status": info["status"], "observation": observation}
                else:
                    feedback = dict(result)
                    if capture:
                        feedback["observation"] = response["step_result"][0]
                    observation = feedback.get("observation")
                validate_receipt(feedback, monitor.step)
                # Observation processing or delivery cannot erase confirmed progress.
                confirmed_feedback = {**feedback, "capture": response} if capture else feedback
                monitor.accept(feedback)
                count = feedback["executed_actions"]
                self._accept_feedback(observation if count else self.last_obs, count, was_valid)
            except ExecutionSyncError as exception:
                if confirmed_feedback is not None:
                    exception.feedback = confirmed_feedback
                    exception.execution_uncertain = False
                raise
            except Exception as exception:
                raise monitor.lost(
                    f"action RPC/receipt failed: {exception}", feedback=confirmed_feedback, execution_uncertain=confirmed_feedback is None
                ) from exception
            if feedback.get("rejection"):
                raise ActionRejected(feedback["rejection"])
            if capture or tuple_result:
                return response
            # Large observations travel in the observer event, not tool-result text.
            result.pop("observation", None)
            return result

    @property
    def episode_ended(self) -> bool:
        """判断是否已收到回合结束信号。"""
        with self._execution_lock:
            return self._execution.ended

    def invalidate_execution(self) -> None:
        """模型状态不确定时锁定控制入口。"""
        with self._execution_lock:
            self._history_valid = False
            self._execution.trusted = False

    def unregister_policy_observer(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """释放策略同步器，保留运行时管理的资源。"""
        with self._execution_lock:
            monitor = self._execution
            if monitor.policy_observer != callback:
                return
            try:
                self.end_execution()
            finally:
                self._history_valid = self._history_valid and monitor.trusted
                monitor.policy_observer = None
                monitor.closed = False
