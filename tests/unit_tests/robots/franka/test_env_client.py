# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证环境客户端发出的 RPC 请求及返回值。

Offline tests for the Franka RPC client contract."""

from __future__ import annotations
import numpy as np
from environments.real_world.franka.robot_connection_and_control.robot_command_client import FrankaEnvClient


class FakeRpcClient:
    """记录调用并返回带方法标识的确定结果。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict, float | None]] = []

    def call(self, method: str, args: tuple = (), kwargs: dict | None = None, *, timeout_s: float | None = None):
        payload = kwargs or {}
        self.calls.append((method, args, payload, timeout_s))
        return {"method": method, **payload}


def test_franka_client_uses_explicit_env_methods():
    rpc_client = FakeRpcClient()
    franka_env_client = FrankaEnvClient(rpc_client)

    franka_env_client.move_delta([0.01, 0.0, -0.02])
    franka_env_client.rotate_delta([0.0, 0.0, 0.1])
    franka_env_client.set_gripper(open=True)
    franka_env_client.chunk_step(np.zeros((2, 7), dtype=np.float64))

    calls_by_method = {method: payload for method, _, payload, _ in rpc_client.calls}
    assert set(calls_by_method) == {"env.get_env_meta", "env.reset", "env.move_delta", "env.rotate_delta", "env.set_gripper", "env.chunk_step"}
    np.testing.assert_allclose(calls_by_method["env.move_delta"]["delta_xyz"], np.array([0.01, 0.0, -0.02], dtype=np.float32))
    assert calls_by_method["env.set_gripper"] == {"open": True}
    assert calls_by_method["env.chunk_step"]["actions"].dtype == np.float32
