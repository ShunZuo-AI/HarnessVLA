# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""验证环境服务的启动与请求处理。

Offline test for the dual-Franka RPC facade/client round-trip over HTTP."""

from __future__ import annotations
import threading
import numpy as np
from environments.real_world.dual_franka.robot_connection_and_control.robot_command_client import DualFrankaEnvClient
from environments.real_world.dual_franka.robot_connection_and_control.robot_command_server import DualFrankaEnvFacade
from harnessvla.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer


class FakeBackend:
    def get_env_meta(self):
        return {"ok": True}

    def reset(self):
        return {"ok": True}

    def get_robot_state(self):
        return {}

    def get_observation(self):
        return {}

    def get_camera_meta(self):
        return {}

    def move_delta(self, arm, delta_xyz):
        return {"arm": arm, "delta_xyz": np.asarray(delta_xyz)}

    def rotate_delta(self, arm, delta_rpy):
        return {"arm": arm, "delta_rpy": np.asarray(delta_rpy)}

    def set_gripper(self, arm, *, open):
        return {"arm": arm, "open": open}

    def chunk_step(self, actions, *, return_all_frames=False):
        return {"actions": np.asarray(actions), "return_all_frames": return_all_frames}

    def recover_joint_posture(self, *, reason="", return_to_start=True):
        return {"ok": True, "reason": reason, "return_to_start": return_to_start}


def test_dual_franka_client_and_facade_round_trip_numpy_over_http():
    facade = DualFrankaEnvFacade(FakeBackend())
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        dual_franka_env_client = DualFrankaEnvClient(HttpRpcClient(f"http://{host}:{port}"))
        result = dual_franka_env_client.move_arm_by_xyz_offset("right", [0.01, 0.0, -0.02])
        recovery = dual_franka_env_client.recover_joint_posture(reason="joint drift")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result["arm"] == "right"
    np.testing.assert_allclose(result["delta_xyz"], [0.01, 0.0, -0.02])
    assert recovery == {"ok": True, "reason": "joint drift", "return_to_start": True}
