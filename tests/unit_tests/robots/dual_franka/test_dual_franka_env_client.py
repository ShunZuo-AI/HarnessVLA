# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证环境客户端发出的 RPC 请求及返回值。

Offline tests for the dual-Franka RPC client contract."""

from __future__ import annotations
import numpy as np
from environments.real_world.dual_franka.robot_connection_and_control.robot_command_client import DualFrankaEnvClient


class FakeRpcClient:
    """记录调用并返回带方法标识的确定结果。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict, float | None]] = []

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None):
        payload = kwargs or {}
        self.calls.append((method, args, payload, timeout_s))
        return {"method": method, **payload}


class StatesRpcClient(FakeRpcClient):
    """返回动作调用后最新状态的替代服务。"""

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None):
        if method in ("env.move_delta", "env.rotate_delta", "env.set_gripper"):
            return {"ok": True, "states": np.full(20, 0.25, dtype=np.float32)}
        if method == "env.get_observation":
            return {"main_images": np.zeros((8, 8, 3), dtype=np.uint8), "states": np.full(20, 0.5, dtype=np.float32)}
        return super().call(method, args, kwargs, timeout_s=timeout_s)


def test_dual_franka_client_uses_explicit_env_methods():
    rpc_client = FakeRpcClient()
    dual_franka_env_client = DualFrankaEnvClient(rpc_client)

    dual_franka_env_client.move_arm_by_xyz_offset("left", [0.01, 0.0, -0.02])
    dual_franka_env_client.rotate_arm_by_rpy_offset("right", [0.0, 0.0, 0.1])
    dual_franka_env_client.set_gripper_open("left", open=True)
    dual_franka_env_client.chunk_step(np.zeros((2, 20), dtype=np.float64))

    assert [call[0] for call in rpc_client.calls] == [
        "env.get_env_meta",
        "env.reset",
        "env.move_delta",
        "env.rotate_delta",
        "env.set_gripper",
        "env.chunk_step",
    ]
    assert rpc_client.calls[2][2]["arm"] == "left"
    np.testing.assert_allclose(rpc_client.calls[2][2]["delta_xyz"], np.array([0.01, 0.0, -0.02], dtype=np.float32))
    assert rpc_client.calls[3][2]["arm"] == "right"
    assert rpc_client.calls[4][2] == {"arm": "left", "open": True}
    assert rpc_client.calls[5][2]["actions"].dtype == np.float32


def test_dual_franka_client_refreshes_states_from_primitives():
    """实时观测应覆盖上一原语缓存的状态。"""
    dual_franka_env_client = DualFrankaEnvClient(StatesRpcClient())

    dual_franka_env_client.set_gripper_open("left", open=True)
    observation = dual_franka_env_client.get_observation()

    np.testing.assert_allclose(observation["states"], np.full(20, 0.5, dtype=np.float32))
