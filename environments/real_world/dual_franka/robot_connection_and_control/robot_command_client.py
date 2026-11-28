# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""dual_franka 接入，通过 RPC 连接环境服务，转发观测、重置和动作请求。"""

from __future__ import annotations
from typing import Any
import numpy as np
from environments.real_world.franka.robot_connection_and_control.robot_command_client import FrankaEnvClient
from harnessvla.utils.rpc import RpcClient

motion_timeout_s = 120.0
recovery_timeout_s = 240.0


class DualFrankaEnvClient(FrankaEnvClient):
    """通过 RPC 访问 RLinf 双臂 Franka 环境。"""

    def __init__(self, client: RpcClient, *, reset_on_connect: bool = True) -> None:
        super().__init__(client, reset_on_connect=False)
        if not reset_on_connect and self.meta.get("explicit_reset_only") is not True:
            raise RuntimeError("operator-mediated reset requires explicit_reset_only=True; upgrade and restart the external dual-Franka server")
        if reset_on_connect:
            self.reset()

    def get_observation(self) -> dict[str, Any]:
        observation = self._client.call("env.get_observation", timeout_s=self.rpc_timeouts_s["default"])
        if "states" not in observation:
            raise RuntimeError("Dual-Franka server must return live states; restart the updated server")
        self._remember_states(observation["states"])
        return observation

    def move_arm_by_xyz_offset(self, arm: str, delta_xyz: np.ndarray | list[float]) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.move_delta", kwargs={"arm": str(arm), "delta_xyz": np.asarray(delta_xyz, dtype=np.float32)}, timeout_s=motion_timeout_s
        )
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def rotate_arm_by_rpy_offset(self, arm: str, delta_rpy: np.ndarray | list[float]) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.rotate_delta", kwargs={"arm": str(arm), "delta_rpy": np.asarray(delta_rpy, dtype=np.float32)}, timeout_s=motion_timeout_s
        )
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    def set_gripper_open(self, arm: str, *, open: bool) -> dict[str, Any]:
        rpc_response = self._client.call("env.set_gripper", kwargs={"arm": str(arm), "open": bool(open)}, timeout_s=motion_timeout_s)
        self._remember_states(rpc_response.get("states"))
        return rpc_response

    move_delta = move_arm_by_xyz_offset
    rotate_delta = rotate_arm_by_rpy_offset
    set_gripper = set_gripper_open

    def recover_joint_posture(self, *, reason: str = "", return_to_start: bool = True) -> dict[str, Any]:
        rpc_response = self._client.call(
            "env.recover_joint_posture", kwargs={"reason": str(reason), "return_to_start": bool(return_to_start)}, timeout_s=recovery_timeout_s
        )
        self._remember_states(rpc_response.get("states"))
        return rpc_response
