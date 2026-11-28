# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""franka 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from typing import Any
import numpy as np
from harnessvla.environment_runtime.env_client_base import BaseEnvClient
from harnessvla.utils.rpc import RpcClient


class FrankaEnvClient(BaseEnvClient):
    """通过 RPC 访问 RLinf Franka 环境。"""

    rpc_timeouts_s = {
        **BaseEnvClient.rpc_timeouts_s,
        "default": 30.0,
        "env.reset": 180.0,
        "env.move_delta": 120.0,
        "env.rotate_delta": 120.0,
        "env.set_gripper": 120.0,
        "env.chunk_step": 300.0,
    }

    def __init__(self, client: RpcClient, *, reset_on_connect: bool = True) -> None:
        self._client = client
        self._last_states: np.ndarray | None = None
        self.meta = self._client.call("env.get_env_meta", timeout_s=self.rpc_timeouts_s["default"])
        if reset_on_connect:
            self.reset()

    def reset(self) -> dict[str, Any]:
        rpc_response = self._client.call("env.reset", timeout_s=self.rpc_timeouts_s["env.reset"])
        self.last_obs = rpc_response
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def _remember_states(self, states: Any) -> None:
        if states is not None:
            self._last_states = states

    def get_robot_state(self) -> dict[str, Any]:
        robot_state = self._client.call("env.get_robot_state", timeout_s=self.rpc_timeouts_s["default"])
        if self._last_states is not None:
            robot_state["wrapped_state_vector"] = self._last_states
        return robot_state

    def get_observation(self) -> dict[str, Any]:
        observation = self._client.call("env.get_observation", timeout_s=self.rpc_timeouts_s["default"])
        if "states" not in observation and self._last_states is not None:
            observation["states"] = self._last_states
        self._remember_states(observation.get("states"))
        self.last_obs = observation
        return observation

    def get_camera_meta(self) -> dict[str, Any] | None:
        return self._client.call("env.get_camera_meta", timeout_s=self.rpc_timeouts_s["default"])

    def move_delta(self, delta_xyz: np.ndarray | list[float]) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.move_delta", kwargs={"delta_xyz": np.asarray(delta_xyz, dtype=np.float32)}, timeout_s=self.rpc_timeouts_s["env.move_delta"]
        )
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def rotate_delta(self, delta_rpy: np.ndarray | list[float]) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.rotate_delta", kwargs={"delta_rpy": np.asarray(delta_rpy, dtype=np.float32)}, timeout_s=self.rpc_timeouts_s["env.rotate_delta"]
        )
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def set_gripper(self, *, open: bool) -> dict[str, Any]:
        rpc_response = self._client.call("env.set_gripper", kwargs={"open": bool(open)}, timeout_s=self.rpc_timeouts_s["env.set_gripper"])
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def chunk_step(self, actions: np.ndarray, *, return_all_frames: bool = False) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.chunk_step",
            kwargs={"actions": np.asarray(actions, dtype=np.float32), "return_all_frames": bool(return_all_frames)},
            timeout_s=self.rpc_timeouts_s["env.chunk_step"],
        )
        observation = rpc_response.get("observation")
        if isinstance(observation, list) and observation:
            self._remember_states(observation[-1].get("states"))
        elif isinstance(observation, dict):
            self._remember_states(observation.get("states"))
        return rpc_response
