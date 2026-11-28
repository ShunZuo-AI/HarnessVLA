# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""robotwin 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from collections import deque
from typing import Any
import numpy as np
from environments.simulation.robotwin.planner_tools.robot_action_format import qpos_history_capacity
from environments.simulation.robotwin.register_robot_environment import (
    RoboTwinActionType,
    robotwin_camera_names,
    robotwin_read_timeout_s,
    robotwin_state_change_timeout_s,
    robotwin_status_keys,
)
from harnessvla.environment_runtime.env_client_base import BaseEnvClient
from harnessvla.utils.rpc import RpcClient


class RoboTwinEnvClient(BaseEnvClient):
    """访问单个标准 RLinf RoboTwin 环境。"""

    rpc_timeouts_s = {**BaseEnvClient.rpc_timeouts_s, "default": robotwin_read_timeout_s}

    def __init__(self, client: RpcClient, *, expected_meta: dict[str, Any]):
        self._qpos_history: deque[np.ndarray] = deque(maxlen=qpos_history_capacity)
        self._history_complete = False
        self.terminated = False
        self.truncated = False
        self._expected_seed = int(expected_meta["seed"])
        super().__init__(client, expected_meta=expected_meta)
        self.server_meta = dict(expected_meta)
        execution = self.server_meta.get("execution", {})
        self.execution_capabilities = dict(execution) if isinstance(execution, dict) else {}

    @staticmethod
    def _require_result_tuple(result: Any, size: int, method: str) -> tuple:
        if not isinstance(result, (list, tuple)) or len(result) != size:
            raise TypeError(f"{method} must return a {size}-item tuple, got {result!r}")
        return tuple(result)

    def _require_common_active(self) -> None:
        if self.terminated or self.truncated:
            raise RuntimeError("RoboTwin common episode is terminal; reset is required")

    @staticmethod
    def _validate_action_request(action_type: Any, actions: Any) -> np.ndarray:
        if action_type not in ("qpos", "ee"):
            raise ValueError("action_type must be 'qpos' or 'ee'")
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim == 1:
            array = array[None, :]
        expected_dim = 14 if action_type == "qpos" else 16
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != expected_dim:
            raise ValueError(f"{action_type} actions must have shape [N,{expected_dim}], N >= 1")
        if not np.isfinite(array).all():
            raise ValueError(f"{action_type} actions must contain only finite values")
        return array

    @staticmethod
    def _require_episode_status(info: Any) -> dict[str, Any]:
        """校验执行结果并读取原生回合状态。"""
        if not isinstance(info, dict):
            raise TypeError(f"common execution info must be a mapping, got {info!r}")
        status = info.get("episode_status")
        if not isinstance(status, dict):
            raise TypeError(f"episode_status must be a mapping, got {status!r}")
        missing = [key for key in robotwin_status_keys if key not in status]
        if missing:
            raise ValueError(f"episode_status is missing {missing}: {status!r}")
        return status

    @property
    def qpos_history(self) -> np.ndarray:
        """返回含重置初始状态的真实关节历史，不伪造缺失步骤。"""
        if not self._history_complete:
            raise RuntimeError("Complete history is unavailable; reset the episode using an EnvServer with per-step qpos feedback")
        return np.stack(self._qpos_history)

    def record_qpos_history(self, info: dict[str, Any]) -> None:
        history_complete = self._history_complete
        self._history_complete = False
        steps = info.get("per_step", [])
        if len(steps) != info.get("executed_actions") or any("qpos_target14" not in step for step in steps):
            self._qpos_history.clear()
            return
        for step in steps:
            self._append_qpos(step["qpos_target14"])
        self._history_complete = history_complete

    def _append_qpos(self, value: Any) -> None:
        state = np.asarray(value, dtype=np.float64)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("qpos_target14 must be finite with shape (14,)")
        self._qpos_history.append(state.copy())

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """按任务种子重置并校验原生结果。"""
        self._history_complete = False
        result = self._client.call("env.reset", timeout_s=self.rpc_timeouts_s["env.reset"])
        observation, info = self._require_result_tuple(result, 2, "env.reset")
        if not isinstance(observation, dict):
            raise TypeError(f"RoboTwin reset observation must be a mapping, got {observation!r}")
        status = self._require_episode_status(info)
        if status["actual_seed"] != self._expected_seed:
            raise ValueError(f"reset did not use the requested seed: {info!r}")
        if not isinstance(info.get("instruction"), str):
            raise TypeError("reset instruction must be a string")
        self.last_obs = observation
        self.last_reset_info = dict(info)
        self.last_info = info
        self.terminated = False
        self.truncated = False
        self._qpos_history.clear()
        initial = info.get("robot_state", {}).get("qpos_target14")
        if initial is not None:
            self._append_qpos(initial)
            self._history_complete = True
        return observation, info

    def step(self, action, *, action_type: RoboTwinActionType = "qpos") -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """执行单步 RoboTwin 动作并缓存回合状态。"""
        flat = self._validate_action_request(action_type, action)
        if flat.shape[0] != 1:
            raise ValueError("RoboTwin common action must be a single action")
        flat = flat[0]
        self._require_common_active()
        history_complete = self._history_complete
        self._history_complete = False  # A failed RPC may still have moved the robot.
        rpc_response = self._client.call("env.step", args=(flat,), kwargs={"action_type": action_type}, timeout_s=robotwin_state_change_timeout_s)
        rpc_response = self._require_result_tuple(rpc_response, 5, "env.step")
        _, _, terminated, truncated, info = rpc_response
        self._require_episode_status(info)
        self.last_obs = rpc_response[0]
        self.last_info = info
        self.terminated |= bool(np.asarray(terminated).any())
        self.truncated |= bool(np.asarray(truncated).any())
        self._history_complete = history_complete
        self.record_qpos_history(info)
        return rpc_response

    def chunk_step(self, actions, *, action_type: RoboTwinActionType = "qpos", return_all_frames: bool = False) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """执行 RoboTwin 动作块并缓存最终回合状态。"""
        array = self._validate_action_request(action_type, actions)
        if return_all_frames and self.execution_capabilities.get("chunk_step_all_frames", True) is not True:
            raise ValueError("env.chunk_step does not support return_all_frames=True")
        self._require_common_active()
        history_complete = self._history_complete
        self._history_complete = False
        result = self._client.call(
            "env.chunk_step",
            args=(array,),
            kwargs={"action_type": action_type, "return_all_frames": return_all_frames},
            timeout_s=robotwin_state_change_timeout_s,
        )
        result = self._require_result_tuple(result, 5, "env.chunk_step")
        _, _, terminated, truncated, info = result
        self._require_episode_status(info)
        n_executed = info.get("executed_actions")
        if isinstance(n_executed, bool) or not isinstance(n_executed, int) or not 1 <= n_executed <= len(array):
            raise ValueError(f"invalid RoboTwin chunk result: {result!r}")
        observation_field = result[0]
        if return_all_frames:
            if not isinstance(observation_field, dict) or "frames" not in observation_field or "final" not in observation_field:
                raise TypeError("RoboTwin return_all_frames=True must return a {'frames','final'} payload, got " + repr(observation_field))
            self.last_obs = observation_field["final"]
        else:
            self.last_obs = observation_field
        self.last_info = info
        self.terminated |= bool(np.asarray(terminated).any())
        self.truncated |= bool(np.asarray(truncated).any())
        self._history_complete = history_complete
        self.record_qpos_history(info)
        return result

    def render_camera(self, camera_name: str, *, depth: bool = False) -> Any:
        """渲染 RoboTwin 相机，可包含深度。"""
        if camera_name not in robotwin_camera_names:
            raise ValueError(f"unknown RoboTwin camera {camera_name!r}; available={list(robotwin_camera_names)}")
        if not isinstance(depth, bool):
            raise TypeError("RoboTwin camera depth flag must be bool")
        return super().render_camera(camera_name, depth=depth)

    def get_camera_meta(self, camera_name: str) -> dict[str, Any]:
        """返回指定 RoboTwin 相机的标定数据。"""
        if camera_name not in robotwin_camera_names:
            raise ValueError(f"unknown RoboTwin camera {camera_name!r}; available={list(robotwin_camera_names)}")
        return super().get_camera_meta(camera_name)

    def get_task_language(self) -> str:
        """返回当前 RoboTwin 任务指令。"""
        task_language = super().get_task_language()
        if not isinstance(task_language, str):
            raise TypeError(f"RoboTwin task language must be a string: {task_language!r}")
        return task_language

    def plan_arm_path(self, arm: str, target_pose) -> dict[str, Any]:
        """为目标末端位姿规划原生机械臂路径。"""
        return self._client.call("env.plan_arm_path", kwargs={"arm": arm, "target_pose": target_pose}, timeout_s=robotwin_read_timeout_s)
